#!/usr/bin/env python3
# inference.py - Kuunda Credit Scoring Engine
# Usage:
#   python scripts/inference.py --input s3://kuunda-datascience-challenge/DS_takehome_data/ --output scored.csv
#   python scripts/inference.py --input local_data.csv --output scored.csv --id-col customer_id

import os, math, json, uuid, hashlib, argparse, warnings
import numpy as np
import pandas as pd
import joblib, s3fs
from datetime import datetime, timezone
from dotenv import load_dotenv

warnings.filterwarnings("ignore")
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "..", "model_assets")
MODEL_PATH = os.path.join(ASSETS_DIR, "model_pipeline.joblib")
META_PATH  = os.path.join(ASSETS_DIR, "model_metadata.json")
LOG_PATH   = os.path.join(ASSETS_DIR, "inference_log.jsonl")


# ── Model loading with hash verification ─────────────────────────────────────
def load_model(model_path=MODEL_PATH, metadata_path=META_PATH, verify_hash=True):
    with open(metadata_path) as f:
        metadata = json.load(f)
    pipeline = joblib.load(model_path)
    if verify_hash and "model_sha256" in metadata:
        with open(model_path, "rb") as f:
            actual = hashlib.sha256(f.read()).hexdigest()
        if actual != metadata["model_sha256"]:
            raise ValueError(f"Model SHA-256 mismatch. File may be corrupted.")
    return pipeline, metadata


# ── Score conversion ──────────────────────────────────────────────────────────
def prob_to_score(prob, base_score=600, pdo=20, base_odds=50):
    prob   = np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)
    factor = pdo / math.log(2)
    offset = base_score + factor * math.log(base_odds)
    return np.round(offset - factor * np.log(prob / (1 - prob))).astype(int)


# ── S3 helpers with magic-bytes format detection ──────────────────────────────
def _make_fs():
    return s3fs.S3FileSystem(
        key=os.environ["AWS_ACCESS_KEY_ID"],
        secret=os.environ["AWS_SECRET_ACCESS_KEY"],
        client_kwargs={"region_name": os.environ.get("AWS_DEFAULT_REGION", "us-east-1")},
    )

# Magic bytes: hex-encoded to avoid escape issues in embedded scripts
_MAGIC = {
    bytes.fromhex("50415231"): "parquet",   # PAR1
    bytes.fromhex("4f524301"): "orc",       # ORC + chr(1)
    bytes.fromhex("1f8b"):     "gzip",      # gzip
}

def _detect_format(fs, path):
    with fs.open(path, "rb") as f:
        header = f.read(4)
    for magic, fmt in _MAGIC.items():
        if header[:len(magic)] == magic:
            return fmt
    try:
        header.decode("utf-8")
        return "csv"
    except UnicodeDecodeError:
        return "unknown"

def _load_part(fs, path, fmt):
    with fs.open(path, "rb") as f:
        if fmt == "parquet":
            return pd.read_parquet(f)
        elif fmt == "orc":
            import pyarrow.orc as orc
            return orc.read_table(f).to_pandas()
        elif fmt == "gzip":
            return pd.read_csv(f, compression="gzip")
        else:
            return pd.read_csv(f)

def load_data(path, chunk_size=None):
    if path.startswith("s3://"):
        fs  = _make_fs()
        s3p = path[len("s3://"):]
        if fs.isfile(s3p):
            files = [s3p]
        else:
            files = sorted([f for f in fs.ls(s3p) if fs.info(f)["size"] > 0])
        if not files:
            raise FileNotFoundError(f"No files found at: {path}")
        fmt = _detect_format(fs, files[0])
        print(f"  Detected format: {fmt}  ({len(files)} part file(s))")
        parts = [_load_part(fs, f, fmt) for f in files]
        return pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    if path.endswith(".csv"):
        return pd.read_csv(path)
    if path.endswith(".gz"):
        return pd.read_csv(path, compression="gzip")
    return pd.read_parquet(path)


# ── Inference ─────────────────────────────────────────────────────────────────
def run_inference(df, pipeline, metadata, id_col=None, chunk_size=10000):
    feature_names = metadata["feature_names"]
    threshold     = metadata.get("opt_threshold", 0.5)

    for col in set(feature_names) - set(df.columns):
        print(f"  Warning: missing feature {col!r} — filling with 0")
        df[col] = 0.0

    chunks  = [df[i:i+chunk_size] for i in range(0, len(df), chunk_size)]
    results = []
    for chunk in chunks:
        X         = chunk[feature_names]
        probs     = pipeline.predict_proba(X)[:, 1]
        scores    = prob_to_score(probs)
        decisions = np.where(probs >= threshold, "DECLINE", "APPROVE")
        r = pd.DataFrame({
            "default_probability": probs.round(4),
            "credit_score"       : scores,
            "decision"           : decisions,
        })
        if id_col and id_col in chunk.columns:
            r.insert(0, id_col, chunk[id_col].values)
        results.append(r)
    return pd.concat(results, ignore_index=True)


# ── Structured inference logging ──────────────────────────────────────────────
def log_run(results, metadata, input_path, output_path):
    entry = {
        "run_id"          : str(uuid.uuid4()),
        "timestamp_utc"   : datetime.now(timezone.utc).isoformat(),
        "model_id"        : metadata.get("model_id", "unknown"),
        "model_version"   : metadata.get("model_version", {}).get("id", "unknown"),
        "input_path"      : input_path,
        "output_path"     : output_path,
        "n_records"       : int(len(results)),
        "approve_rate"    : round(float((results["decision"] == "APPROVE").mean()), 4),
        "avg_default_prob": round(float(results["default_probability"].mean()), 4),
        "p50_score"       : int(results["credit_score"].median()),
    }
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "
")
    return entry


# ── CLI entry point ───────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Kuunda Credit Scoring Inference")
    parser.add_argument("--input",     required=True,  help="Input path (local or s3://)")
    parser.add_argument("--output",    required=True,  help="Output CSV path")
    parser.add_argument("--id-col",    default=None,   help="Customer ID column name")
    parser.add_argument("--model",     default=MODEL_PATH)
    parser.add_argument("--metadata",  default=META_PATH)
    parser.add_argument("--no-verify", action="store_true", help="Skip SHA-256 hash check")
    parser.add_argument("--chunk-size",default=10000,  type=int)
    args = parser.parse_args()

    print(f"Loading model from {args.model}")
    pipeline, metadata = load_model(args.model, args.metadata, verify_hash=not args.no_verify)
    print(f"  model_id  : {metadata.get('model_id','?')}")
    print(f"  version   : {metadata.get('model_version',{}).get('id','?')}")
    print(f"  trained   : {metadata['trained_at']}")
    print(f"  threshold : {metadata.get('opt_threshold',0.5):.4f}")
    gini = metadata.get("performance_metrics",{}).get("Gini (Calibrated)",
           metadata.get("performance_metrics",{}).get("Gini (Test)", "N/A"))
    print(f"  Gini      : {gini}")

    print(f"
Loading data from {args.input}")
    df = load_data(args.input)
    print(f"  Rows: {df.shape[0]:,}  Cols: {df.shape[1]}")

    print("
Running inference...")
    results = run_inference(df, pipeline, metadata,
                            id_col=args.id_col, chunk_size=args.chunk_size)

    results.to_csv(args.output, index=False)

    entry = log_run(results, metadata, args.input, args.output)
    print(f"
✓ Scored {len(results):,} customers  ->  {args.output}")
    print(f"  APPROVE : {(results['decision']=='APPROVE').sum():,}  ({(results['decision']=='APPROVE').mean():.1%})")
    print(f"  DECLINE : {(results['decision']=='DECLINE').sum():,}  ({(results['decision']=='DECLINE').mean():.1%})")
    print(f"  Avg prob: {results['default_probability'].mean():.4f}")
    print(f"  Median score: {results['credit_score'].median():.0f}")
    print(f"  run_id  : {entry['run_id']}")


if __name__ == "__main__":
    main()
