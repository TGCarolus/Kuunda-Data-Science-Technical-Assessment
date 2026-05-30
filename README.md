# Kuunda Data Science Technical Assessment

**Candidate:** Timothy Carolus
**Methodology:** Weight of Evidence (WoE) → Logistic Regression credit scorecard with Platt calibration — the industry-standard Basel II/III approach for interpretable, auditable credit risk models.

---

## Project Structure

```
Kuunda/
├── notebooks/
│   ├── task1_default_risk.ipynb       # End-to-end ML pipeline: EDA → WoE → LR → calibration → backtesting
│   ├── task2_production.ipynb         # Production packaging: serialisation, metadata, load_model(), inference demo
│   └── task3_business_ethics.ipynb    # Business and ethical Q&A (grounded in model outputs)
├── model_assets/
│   ├── model_pipeline.joblib          # CalibratedClassifierCV (WoE BinningProcess + LR + Platt calibration)
│   ├── model_metadata.json            # Features, IV table, scorecard, metrics, model card, version registry
│   └── inference_log.jsonl            # Structured log of every scoring run (run_id, approve_rate, score stats)
├── scripts/
│   └── inference.py                   # Standalone CLI scoring engine (S3 + local, batched, logged)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
pip install lightgbm   # optional — required for champion-challenger cell in Task 1
```

### 2. Credentials

Place `datascience_trainees_accessKeys.csv` in the project root. The first notebook cell reads it and writes `.env` automatically. Credentials are never hardcoded or committed.

### 3. Run the notebooks in order

| Notebook | What it does |
|---|---|
| `task1_default_risk.ipynb` | Loads data from S3, EDA, trains WoE+LR scorecard, calibrates probabilities, backtests. Saves artefacts to `model_assets/`. |
| `task2_production.ipynb` | Packages the model for production. Saves `model_pipeline.joblib` + `model_metadata.json`. Writes `scripts/inference.py`. |
| `task3_business_ethics.ipynb` | Answers business and ethical assessment questions with live model numbers. |

### 4. Run inference on new data

```bash
# From the S3 prefix (multi-part, extensionless CSV files — auto-detected)
python scripts/inference.py \
  --input s3://kuunda-datascience-challenge/DS_takehome_data/ \
  --output scored.csv \
  --id-col customerid

# From a local file
python scripts/inference.py \
  --input new_customers.csv \
  --output scored.csv \
  --id-col customerid

# Large datasets — process in 10k-row chunks to avoid OOM
python scripts/inference.py \
  --input s3://bucket/large_dataset/ \
  --output scored.csv \
  --chunk-size 10000
```

Output columns: `customerid` (if `--id-col` set), `default_probability`, `credit_score`, `decision` (APPROVE / DECLINE).

---

## Model Performance (final trained model)

| Metric | Value |
|---|---|
| **Gini coefficient (OOT, calibrated)** | **0.47** |
| KS statistic (OOT, calibrated) | 0.36 |
| ROC-AUC (OOT, calibrated) | 0.735 |
| Calibrated decision threshold | 0.070 (7.0% default probability) |
| Score PSI (train → OOT) | 0.021 — Stable |
| Top-3 decile default capture | ~61% (random baseline: 30%) |
| Training cohort | 75,268 loans, 8.4% default rate |
| OOT test cohort | 18,817 loans, 10.1% default rate |
| Training window | 2024-03-01 to 2024-06-05 (4 months) |

---

## Methodology

### Why WoE + Logistic Regression?

This choice comes from direct production experience. At Praelexis, credit scorecards built on this methodology were deployed in production for **Betterbanc** (credit scoring) and **Dotsure** (telematics-based risk). The recurring lesson across those engagements was that gradient boosting models were straightforward to tune but created significant governance friction — compliance reviews, stakeholder sign-off, and model governance all moved faster when a risk officer or regulator could inspect a printed scorecard table rather than SHAP plots. WoE + LR eliminates that friction at negligible performance cost on well-structured transactional data.

The affordability classification work at **AffordHub** reinforced a related point: in financial decision pipelines, the cost of a model being *unexplainably wrong* often exceeds the cost of a model being *slightly less accurate*.

| Consideration | Why it matters in practice |
|---|---|
| Explainability | Each feature contributes additive log-odds points — any decision is traceable to specific bins; regulators audit without ML expertise |
| Regulatory fit | Basel II/III standard; aligned with governance requirements encountered in production credit deployments |
| Class imbalance | WoE down-weights sparse bins; `class_weight='balanced'` corrects minority-class underrepresentation without synthetic resampling |
| Scorecard output | Coefficients × WoE values → integer points per feature → total score; same format used in production at Betterbanc |
| Calibration | Platt scaling maps inflated `class_weight='balanced'` scores to empirical default probabilities |
| Missing data | WoE assigns missings to a dedicated bin — no imputation step that can introduce leakage |

### Training metric

**Primary: ROC-AUC / Gini coefficient.** Accuracy is unreliable at 8.7% class imbalance — a trivial all-non-default classifier achieves >91% accuracy while being useless. Gini directly measures rank-ordering power, which is the operational property that matters for a credit decision system.

### Scorecard

Base score = 600, PDO = 20 (points to double the odds). Higher score = lower default risk. South African retail credit convention, matching Praelexis financial services engagements.

### Champion-Challenger

A LightGBM challenger (WoE-transformed features, `max_depth=4`, Platt-calibrated) is implemented in Notebook 1, Section 1c.5. Its Gini is compared to the WoE+LR champion on the same OOT test set, with a documented decision framework for when the performance gap justifies promoting the challenger despite the explainability cost.

### Backtesting

- **Out-of-Time split** on `date_add` (80th percentile cutoff) — avoids temporal leakage from random splits
- **Population Stability Index (PSI)** — all 135 input features monitored; `feature_45_is_zero` flagged at PSI = 0.141 (Monitor zone) in the OOT period
- **Decile lift analysis** — top-3 deciles capture ~61% of defaults (2× random baseline)

---

## Production Features (Task 2)

| Feature | Implementation |
|---|---|
| Model serialisation | `joblib` compress=3; `CalibratedClassifierCV` round-trip verified |
| SHA-256 integrity hash | Saved to `model_metadata.json`; verified by `load_model()` on every load |
| Metadata | Feature names, IV table, scorecard table, performance metrics, model card, version registry |
| `load_model()` | Returns `(pipeline, metadata)`; verifies hash; warns if model >180 days old |
| Input schema validation | `validate_schema()` checks feature names, dtypes, flags extra/missing columns |
| Adverse action reason codes | `get_reason_codes()` returns top-N scorecard features driving a low score |
| Inference logging | Every run appends a JSONL record to `model_assets/inference_log.jsonl` |
| Batch chunking | `--chunk-size` flag in `scripts/inference.py`; defaults to 10,000 rows |
| S3 format detection | Magic-bytes detection (PAR1/ORC/gzip/CSV) handles extensionless part files |

---

## Data

- **Source:** `s3://kuunda-datascience-challenge/DS_takehome_data/`
- **Format:** 4 extensionless CSV part files (~72 MB total) — format auto-detected via magic bytes
- **Size:** 94,085 rows × 70 columns
- **Target:** `default_ind` (binary, 8.73% default rate)
- **Product:** Overdraft only (single-product dataset)
- **Customers:** 21,399 unique customers, average 4.40 loans per customer
- **Date range:** 2024-03-01 to 2024-06-30

---

## Security

- `.env` and `datascience_trainees_accessKeys.csv` are git-ignored and never committed
- All S3 access uses environment variables loaded via `python-dotenv`
- `model_assets/*.joblib` is git-ignored (large binary — commit selectively or use Git LFS)
- `model_pipeline.joblib` is SHA-256 verified on every load to detect tampering or corruption
