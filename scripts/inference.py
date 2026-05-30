#!/usr/bin/env python3
# inference.py - Kuunda Credit Scoring Engine
# Usage: python scripts/inference.py --input s3://kuunda-datascience-challenge/DS_takehome_data/ --output scored.csv
#        python scripts/inference.py --input local_data.parquet --output scored.csv --id-col customer_id
#
# S3 notes:
#   - Pass a full prefix path (e.g. s3://bucket/DS_takehome_data/) for multi-part parquet datasets
#   - Files need not have a .parquet extension — s3fs + pyarrow handle extensionless part files

import os
import math
import json
import argparse
import warnings
import numpy as np
import pandas as pd
import joblib
import s3fs
from dotenv import load_dotenv

warnings.filterwarnings("ignore")

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "..", "model_assets")
MODEL_PATH = os.path.join(ASSETS_DIR, "model_pipeline.joblib")
META_PATH  = os.path.join(ASSETS_DIR, "model_metadata.json")


def load_model(model_path=MODEL_PATH, metadata_path=META_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    pipeline = joblib.load(model_path)
    with open(metadata_path) as f:
        metadata = json.load(f)
    return pipeline, metadata


def prob_to_score(prob, base_score=600, pdo=20, base_odds=50):
    # Convert default probability to integer credit score (higher = lower risk).
    # Formula: score = offset - factor * ln(p/(1-p)), where factor = PDO/ln(2)
    prob   = np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)
    factor = pdo / math.log(2)
    offset = base_score + factor * math.log(base_odds)
    return np.round(offset - factor * np.log(prob / (1 - prob))).astype(int)


_MAGIC = {b"PAR1": "parquet", b"ORC\x01": "orc", b"\x1f\x8b": "gzip"}


def _make_fs():
    return s3fs.S3FileSystem(
        key=os.environ["AWS_ACCESS_KEY_ID"],
        secret=os.environ["AWS_SECRET_ACCESS_KEY"],
        client_kwargs={"region_name": os.environ.get("AWS_DEFAULT_REGION", "us-east-1")},
    )


def _detect_format(fs, path):
    with fs.open(path, "rb") as f:
        header = f.read(4)
    for magic, fmt in _MAGIC.items():
        if header[: len(magic)] == magic:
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


def load_data(path):
    """
    Load a dataset from a local path or S3.
    Detects file format via magic bytes — handles parquet, ORC, gzip CSV, and CSV,
    with or without a file extension. For S3 prefix paths, loads all part files.
    """
    if path.startswith("s3://"):
        fs = _make_fs()
        s3_path = path[len("s3://"):]  # strip scheme for s3fs

        # Resolve to a list of data files (strip zero-byte directory markers)
        if fs.isfile(s3_path):
            files = [s3_path]
        else:
            files = sorted([f for f in fs.ls(s3_path) if fs.info(f)["size"] > 0])
            if not files:
                raise FileNotFoundError(f"No files found at S3 path: {path}")

        fmt = _detect_format(fs, files[0])
        print(f"Detected format: {fmt}  ({len(files)} part file(s))")
        parts = [_load_part(fs, f, fmt) for f in files]
        return pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]

    # Local file — detect by extension, fall back to CSV
    if path.endswith(".csv"):
        return pd.read_csv(path)
    if path.endswith(".gz"):
        return pd.read_csv(path, compression="gzip")
    return pd.read_parquet(path)


def run_inference(df, pipeline, metadata, id_col=None):
    feature_names = metadata["feature_names"]
    threshold     = metadata.get("opt_threshold", 0.5)

    # Fill any features present in training but absent in input
    for col in set(feature_names) - set(df.columns):
        print(f"  Warning: feature '{col}' missing in input — filling with 0")
        df[col] = 0.0

    X         = df[feature_names]
    probs     = pipeline.predict_proba(X)[:, 1]
    scores    = prob_to_score(probs)
    decisions = np.where(probs >= threshold, "DECLINE", "APPROVE")

    result = pd.DataFrame({
        "default_probability": probs.round(4),
        "credit_score"       : scores,
        "decision"           : decisions,
    })
    if id_col and id_col in df.columns:
        result.insert(0, id_col, df[id_col].values)
    return result


def main():
    parser = argparse.ArgumentParser(description="Kuunda Credit Scoring Inference")
    parser.add_argument("--input",    required=True,  help="Input data path (local CSV/Parquet or s3://bucket/key)")
    parser.add_argument("--output",   required=True,  help="Output CSV path")
    parser.add_argument("--id-col",   default=None,   help="Customer identifier column name")
    parser.add_argument("--model",    default=MODEL_PATH, help="Path to model_pipeline.joblib")
    parser.add_argument("--metadata", default=META_PATH,  help="Path to model_metadata.json")
    parser.add_argument("--threshold",default=None, type=float,
                        help="Override decision threshold (default: use value from metadata)")
    args = parser.parse_args()

    print(f"Loading model from {args.model}")
    pipeline, metadata = load_model(args.model, args.metadata)

    if args.threshold is not None:
        metadata["opt_threshold"] = args.threshold
        print(f"Using override threshold: {args.threshold}")

    print(f"Model trained at : {metadata['trained_at']}")
    print(f"Features         : {metadata['n_features']}")
    perf = metadata.get("performance_metrics", {})
    print(f"Gini (test)      : {perf.get('Gini (Test)', 'N/A')}")
    print(f"KS (test)        : {perf.get('KS (Test)', 'N/A')}")
    print(f"Decision threshold: {metadata.get('opt_threshold', 0.5)}")

    print(f"\nLoading data from {args.input}")
    df = load_data(args.input)
    print(f"Data loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")

    print("Running inference...")
    results = run_inference(df, pipeline, metadata, id_col=args.id_col)

    results.to_csv(args.output, index=False)
    print(f"\n✓ Scored {len(results):,} customers -> {args.output}")
    print(f"  APPROVE : {(results['decision'] == 'APPROVE').sum():,}")
    print(f"  DECLINE : {(results['decision'] == 'DECLINE').sum():,}")
    print(f"  Avg default probability : {results['default_probability'].mean():.4f}")
    print(f"  Median credit score     : {results['credit_score'].median():.0f}")


if __name__ == "__main__":
    main()
