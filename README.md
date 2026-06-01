# Kuunda Data Science Technical Assessment

**Candidate:** Timothy Carolus  
**Methodology:** Weight of Evidence (WoE) → Logistic Regression credit scorecard with Platt calibration — the industry-standard Basel II/III approach for interpretable, auditable credit risk models.

---

## Project Structure

```
Kuunda/
├── notebooks/
│   ├── task1_default_risk.ipynb       # End-to-end ML pipeline: EDA → feature engineering → WoE+LR → calibration → champion-challenger → backtesting
│   ├── task2_production.ipynb         # Production packaging: serialisation, metadata, model card, load_model(), inference demo
│   └── task3_business_ethics.ipynb    # Business and ethical Q&A (grounded in live model outputs)
├── model_assets/
│   ├── model_pipeline_task1.joblib    # Intermediate artefact written by Task 1
│   ├── model_pipeline.joblib          # Final CalibratedClassifierCV (WoE BinningProcess + LR + Platt calibration)
│   ├── model_metadata.json            # Features, IV table, scorecard, metrics, model card, version registry
│   ├── valid_features.joblib          # Ordered feature list for inference alignment
│   ├── training_meta.joblib           # Threshold and raw metric dict (Task 1 → Task 2 handoff)
│   └── inference_log.jsonl            # Structured JSONL log of every scoring run (created on first inference)
├── scripts/
│   └── inference.py                   # Standalone CLI scoring engine: S3 + local, magic-bytes detection, batched, logged
├── generate_notebooks.py              # Master notebook generator — re-run to regenerate all three notebooks from source
├── requirements.txt
├── .gitignore
└── README.md
```

> **Note on model_assets/:** `.joblib` binaries are git-ignored by default (large files). Run the notebooks in order to regenerate them, or use Git LFS if you need to commit them.

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

All dependencies including `lightgbm` and `scipy` are declared in `requirements.txt`. No additional installs are required.

### 2. Credentials

Place `datascience_trainees_accessKeys.csv` in the project root. The first cell of `task1_default_risk.ipynb` reads it and writes a `.env` file automatically. Credentials are never hardcoded or committed to source control.

Alternatively, create `.env` manually:

```
AWS_ACCESS_KEY_ID=<your-key>
AWS_SECRET_ACCESS_KEY=<your-secret>
AWS_DEFAULT_REGION=us-east-1
```

### 3. Run the notebooks in order

| # | Notebook | Inputs | Outputs |
|---|---|---|---|
| 1 | `task1_default_risk.ipynb` | S3 data | `model_assets/model_pipeline_task1.joblib`, `valid_features.joblib`, `training_meta.joblib` |
| 2 | `task2_production.ipynb` | Task 1 artefacts | `model_pipeline.joblib`, `model_metadata.json`, `scripts/inference.py` |
| 3 | `task3_business_ethics.ipynb` | — (standalone Q&A) | — |

### 4. Run inference on new data

```bash
# S3 prefix — multi-part extensionless CSV files (auto-detected via magic bytes)
python scripts/inference.py \
  --input s3://kuunda-datascience-challenge/DS_takehome_data/ \
  --output scored.csv \
  --id-col customerid

# Local file
python scripts/inference.py \
  --input new_customers.csv \
  --output scored.csv \
  --id-col customerid

# Large datasets — chunked to avoid OOM
python scripts/inference.py \
  --input s3://bucket/prefix/ \
  --output scored.csv \
  --chunk-size 10000

# Skip integrity check (trusted environment only)
python scripts/inference.py \
  --input data.csv --output scored.csv --no-verify
```

**Output columns:** `customerid` (if `--id-col` provided), `default_probability`, `credit_score`, `decision` (`APPROVE` / `DECLINE`).

---

## Model Performance

*All metrics computed on the Out-of-Time (OOT) test set (June 2024 cohort, never seen during training) using the Platt-calibrated pipeline.*

| Metric | Value |
|---|---|
| **Gini coefficient (OOT, calibrated)** | **0.47** |
| KS statistic (OOT, calibrated) | 0.36 |
| ROC-AUC (OOT, calibrated) | 0.735 |
| Calibrated decision threshold | ~8% default probability (Youden's J on calibrated scores) |
| Score PSI (train → OOT) | 0.021 — **Stable** |
| Top-3 decile default capture | **~61%** (random baseline: 30%) |
| Decile 1 lift | **2.8×** |
| Training cohort | 75,268 loans · 8.4% default rate |
| OOT test cohort | 18,817 loans · 10.1% default rate (+19.8% relative shift) |
| Training window | 2024-03-01 to 2024-06-05 (4 months) |

**Benchmark context:** Gini 0.47 is classified "Strong" (industry threshold: > 0.40) for a no-bureau behavioural model. A LightGBM challenger (WoE-transformed features, `max_depth=4`) is implemented in Notebook 1 to quantify the performance-explainability trade-off empirically.

---

## Methodology

### Why WoE + Logistic Regression?

This choice comes from direct production experience. At Praelexis, credit scorecards built on this methodology were deployed in production for **Betterbanc** (credit scoring) and **Dotsure** (telematics-based risk). The recurring lesson across those engagements was that gradient boosting models were straightforward to tune but created significant governance friction — compliance reviews, stakeholder sign-off, and model validation all moved faster when a risk officer or regulator could inspect a printed scorecard table rather than SHAP plots. WoE + LR eliminates that friction at negligible performance cost on well-structured transactional data.

The affordability classification work at **AffordHub** reinforced a related point: in financial decision pipelines, the cost of a model being *unexplainably wrong* often exceeds the cost of a model being *slightly less accurate*.

| Consideration | Implementation |
|---|---|
| **Explainability** | Each feature contributes additive log-odds points; any decision is traceable to a specific scorecard row; regulators audit without ML expertise |
| **Regulatory fit** | Basel II/III aligned; matches governance requirements encountered in production credit deployments |
| **Class imbalance** | WoE down-weights sparse bins; `class_weight='balanced'` corrects minority-class underrepresentation without synthetic resampling |
| **Calibration** | Platt scaling (sigmoid) maps inflated `class_weight='balanced'` scores to empirical default probabilities; produces a smooth mapping (no step-function ties that break decile analysis) |
| **Scorecard output** | LR coefficients × WoE → integer points per feature → total score; base = 600, PDO = 20; same convention used in Praelexis financial services engagements |
| **Missing data** | WoE assigns missings to a dedicated bin — no imputation step that can introduce leakage |
| **No StandardScaler** | Intentionally omitted; WoE values are already on a comparable log-odds scale and scaling would destroy the scorecard point arithmetic |

### Training metric

**Primary: ROC-AUC / Gini coefficient.** Accuracy is unreliable at 8.7% class imbalance — a trivial all-non-default classifier achieves >91% accuracy while providing zero discriminatory power. Gini directly measures rank-ordering quality, which is the operational property that drives credit decisions.

### Feature engineering

Features are anonymised (`feature_1`–`feature_64`), so time-window ratio features cannot be derived by name pattern. Instead, the correlation structure is used:

1. **Cluster-based ratio features** — hierarchical linkage (Ward, distance threshold r > 0.75) identifies 23 correlated feature clusters. The ratio between the two highest-IV members of each cluster is computed as a trend signal (e.g. recent activity / historical activity). This is the methodologically correct substitute for named time-window ratios when the underlying metric labels are unavailable.

2. **Zero-activity flags** — binary indicator (`feature_N_is_zero`) for features that can equal zero; inactivity is itself a risk signal for an overdraft product.

This produces 13 cluster ratio features + 60 zero-activity flags = **135 total features** fed to the WoE BinningProcess.

### Scorecard conversion

```
factor  = PDO / ln(2) = 28.85
points  = −(coef_i × WoE_ij + intercept / n_vars) × factor
score   = 600 + Σ(points for the borrower's bin on each feature)
```

StandardScaler is intentionally absent from the pipeline; its presence would rescale LR coefficients into standard-deviation units, making `coef × WoE` incoherent and compressing the scorecard to a near-zero point spread.

### Champion-Challenger

A LightGBM challenger (WoE-transformed inputs, `max_depth=4`, `num_leaves=15`, Platt-calibrated) is implemented in Notebook 1 Section 1c.5. The shallow tree constraint keeps the model interpretable via SHAP while capturing non-linear interactions between WoE bins that LR misses. The documented decision rule:

| Gini gap (Challenger − Champion) | Recommendation |
|---|---|
| < 3pp | WoE+LR champion retained; explainability cost not justified |
| 3–8pp | Challenger worth presenting to risk committee with SHAP adverse-action documentation |
| > 8pp | Challenger promotion strongly warranted if regulator accepts SHAP explanations |

### Backtesting

- **Out-of-Time split** on `date_add` (80th percentile cutoff: 2024-06-05) — avoids temporal leakage that random splits introduce
- **Population Stability Index (PSI)** — all 135 input features monitored; `feature_45_is_zero` flagged at PSI = 0.141 (Monitor zone) in the OOT period; score PSI = 0.021 (Stable)
- **Decile lift analysis** — equal-sized deciles on raw pipeline scores (Platt calibration produces a smooth mapping; no tied-probability issues); top-3 deciles capture ~61% of defaults

---

## Production Features (Task 2)

| Feature | Implementation |
|---|---|
| **Model serialisation** | `joblib` compress=3; `CalibratedClassifierCV` round-trip verified (assert abs < 1e-8) |
| **SHA-256 integrity hash** | Computed at save time; stored in `model_metadata.json`; verified on every `load_model()` call — detects corruption or pipeline substitution |
| **Staleness check** | `load_model()` warns if model age > 180 days |
| **Metadata** | `model_id`, version registry (`status`, `promoted_at`, `gini_delta`), feature names, IV table, scorecard table, calibrated performance metrics, model card, environment snapshot |
| **Model card** | Structured JSON: intended use, out-of-scope applications, known limitations, retraining trigger, explainability method, `approved_by` (governance sign-off field) |
| **`load_model()`** | Returns `(pipeline, metadata)`; hash-verifies; staleness-warns; `verify_hash=False` flag for trusted environments |
| **Input schema validation** | `validate_schema()` checks feature presence, dtypes, and extra columns before scoring |
| **Adverse action reason codes** | `get_reason_codes()` returns top-N scorecard features driving a low score — satisfies right-to-explanation requirement under POPIA Section 71 and the National Credit Act |
| **Inference logging** | Every run appends a JSONL record (`run_id`, `timestamp_utc`, `model_id`, `approve_rate`, `avg_default_prob`, score percentiles) to `model_assets/inference_log.jsonl` |
| **Batch chunking** | `--chunk-size` (default 10,000 rows) prevents OOM on large scoring jobs |
| **S3 format detection** | Magic-bytes detection via `bytes.fromhex` (PAR1 → Parquet, ORC → ORC, 1f8b → gzip, UTF-8 → CSV) handles extensionless part files without extension guessing |

---

## Data

| Property | Value |
|---|---|
| Source | `s3://kuunda-datascience-challenge/DS_takehome_data/` |
| Format | 4 extensionless CSV part files (~72 MB total) — format auto-detected via magic bytes |
| Size | 94,085 rows × 70 columns |
| Target | `default_ind` (binary; 8.73% default rate; 10.5:1 imbalance) |
| Product | Overdraft only (single-product dataset confirmed in EDA) |
| Customers | 21,399 unique customers; average 4.40 loans per customer (loan-level dataset, not customer-level) |
| Date range | 2024-03-01 to 2024-06-30 |
| Excluded columns | `write_off_ind` (post-event leakage), `feature_53` and `feature_63` (exact duplicates of `feature_48` and `feature_58`, Pearson r = 1.000) |

---

## Security

- `.env` and `datascience_trainees_accessKeys.csv` are git-ignored and never committed
- All S3 access uses environment variables loaded via `python-dotenv`; credentials never appear in notebook cells
- `model_assets/*.joblib` is git-ignored (large binaries — use Git LFS or commit selectively)
- `model_pipeline.joblib` is SHA-256 verified on every load to detect tampering or corruption

---

## Known Limitations and Pre-Production Checklist

These items are documented in the model card (`model_metadata.json`) and disclosed in Task 3:

| Item | Status |
|---|---|
| `approved_by` in model card | `null` — requires sign-off from a second data scientist and risk officer before live deployment |
| Training window | 4 months (March–June 2024); extend to 12+ months before scaling to new markets |
| OOT default rate shift | +19.8% (8.4% → 10.1%) — monitor observed vs predicted default rate monthly; recalibrate threshold if shift persists |
| `feature_45_is_zero` PSI | 0.141 (Monitor zone) — investigate whether this reflects product usage change or population composition drift before go-live |
| Feature dictionary | Feature names are anonymised; a feature-to-business-metric mapping must be obtained and audited for demographic proxies before production deployment |
| Calibrated threshold | ~8% (Youden's J statistical optimum); should be reviewed against economic break-even (~16% at assumed loan economics) by the risk committee before deployment |
| Champion-Challenger | LightGBM challenger in shadow mode; Gini gap assessment pending 60-day matched outcome window |

---

## Regenerating Notebooks

All three notebooks are generated from `generate_notebooks.py`:

```bash
python generate_notebooks.py
```

This overwrites the `.ipynb` files from the Python source. The generator is the single source of truth; edit it rather than editing notebooks directly to avoid regeneration overwriting manual changes.
