# Kuunda Data Science Technical Assessment

Credit default prediction pipeline using a **Weight of Evidence (WoE) → Logistic Regression** scorecard — the industry-standard Basel II/III methodology for interpretable, auditable credit risk models.

---

## Project Structure

```
Kuunda/
├── notebooks/
│   ├── task1_default_risk.ipynb       # End-to-end ML pipeline (EDA → WoE → LR → backtesting)
│   ├── task2_production.ipynb         # Model serialisation, metadata, load function, inference demo
│   └── task3_business_ethics.ipynb    # Business and ethical Q&A
├── model_assets/
│   ├── model_pipeline.joblib          # Fitted sklearn Pipeline (BinningProcess + LR)
│   └── model_metadata.json            # Feature names, IV table, scorecard, metrics, timestamp
├── scripts/
│   └── inference.py                   # Standalone CLI scoring engine
├── generate_notebooks.py              # Re-generates all notebooks from source
├── requirements.txt
├── .env                               # AWS credentials — git-ignored, never committed
└── .gitignore
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Credentials

Place `datascience_trainees_accessKeys.csv` in the project root. The first notebook cell reads it and writes `.env` automatically on first run. Credentials are never hardcoded or committed.

### 3. Run the notebooks in order

| Notebook | What it does |
|---|---|
| `task1_default_risk.ipynb` | Loads data from S3, runs EDA, trains WoE+LR scorecard, backtests. Saves artefacts to `model_assets/`. |
| `task2_production.ipynb` | Packages the model for production. Saves `model_pipeline.joblib` + `model_metadata.json`. Writes `scripts/inference.py`. |
| `task3_business_ethics.ipynb` | Answers business and ethical assessment questions. |

### 4. Run inference on new data

```bash
# From S3 prefix
python scripts/inference.py \
  --input s3://kuunda-datascience-challenge/DS_takehome_data/ \
  --output scored.csv

# From a local file
python scripts/inference.py \
  --input new_customers.parquet \
  --output scored.csv \
  --id-col customerid
```

Output columns: `customerid` (if `--id-col` set), `default_probability`, `credit_score`, `decision` (APPROVE / DECLINE).

---

## Methodology

### Why WoE + Logistic Regression?

This approach is chosen from direct production experience, not just theoretical preference. At Praelexis, credit scorecards and risk models built on this methodology were deployed in production for financial services clients including **Betterbanc** (credit scoring) and **Dotsure** (telematics-based risk). The recurring lesson across those engagements was that gradient boosting models were straightforward to tune but created significant downstream friction — compliance reviews, stakeholder sign-off, and model governance all moved faster when a risk officer or regulator could inspect a printed scorecard table rather than SHAP plots. WoE + LR eliminates that friction at negligible performance cost on well-structured transactional data.

The affordability classification work at **AffordHub** reinforced a related point: in financial decision pipelines, the cost of a model being *unexplainably wrong* often exceeds the cost of a model being *slightly less accurate*. An additive scorecard makes it possible to trace any individual decision to its contributing features in seconds.

| Consideration | Why it matters in practice |
|---|---|
| Explainability | Each feature contributes an additive log-odds term — any decision is traceable to specific bins and points; regulators and risk officers can audit without ML expertise |
| Regulatory fit | Basel II/III standard; accepted by African DFI/MFI regulators; aligns with the governance requirements encountered in production credit deployments |
| Class imbalance | WoE naturally down-weights sparse bins; `class_weight='balanced'` in LR corrects for minority-class underrepresentation without synthetic resampling that can distort real distributions |
| Scorecard output | Coefficients × WoE values → integer points per feature → total score; the same output format used in production scorecards at Betterbanc |
| Missing data | WoE assigns missings to a dedicated bin with its own weight — no imputation step that can introduce leakage or arbitrary assumptions |
| CI/CD compatibility | A serialised sklearn `Pipeline` object is straightforward to version, test, and redeploy; this matches the containerised CI/CD approach used across Praelexis production pipelines |

### Training metric

**Primary:** ROC-AUC / Gini coefficient (= 2×AUC−1). In production credit deployments, accuracy is an unreliable metric under class imbalance — a model that predicts all non-default achieves >90% accuracy on an 8.7% default rate dataset while being useless. Gini and KS directly measure rank-ordering power, which is the operational property that matters: the model needs to separate high-risk borrowers from low-risk ones, not simply classify correctly in aggregate. This framing was applied consistently in the Betterbanc and AffordHub work.

### Scorecard

Base score = 600, PDO (points to double the odds) = 20. Higher score = lower default risk. This parameterisation is the South African retail credit convention and matches what was used in the Praelexis financial services engagements.

### Backtesting

- **Out-of-Time split** on `date_add` (80th percentile cutoff) — correct production simulation; random splits leak temporal patterns and overestimate real-world performance, a pitfall encountered and corrected in earlier credit model iterations
- **Population Stability Index (PSI)** — flags feature drift between training and deployment periods; PSI > 0.2 on a key feature is a retraining trigger in the production monitoring framework
- **Decile lift analysis** — measures how well the score rank-orders risk; top deciles should capture a disproportionate share of defaults, and this table is typically the first thing a credit risk manager asks for

---

## Data

- **Source:** `s3://kuunda-datascience-challenge/DS_takehome_data/`
- **Format:** 4 CSV part files (no extension), ~72 MB total
- **Size:** 94,085 rows × 70 columns
- **Target:** `default_ind` (binary, ~8.7% default rate)
- **Features:** 64 anonymised numeric features (`feature_1` … `feature_64`)
- **Date column:** `date_add` (used for OOT temporal split)

---

## Regenerating Notebooks

If you need to edit notebook source, modify `generate_notebooks.py` and re-run:

```bash
python3 generate_notebooks.py
```

This rewrites all three `.ipynb` files from scratch. Existing cell outputs are cleared.

---

## Security Notes

- `.env` and `datascience_trainees_accessKeys.csv` are git-ignored and never committed
- All S3 access uses environment variables loaded via `python-dotenv`
- `model_assets/*.joblib` is git-ignored (large files — commit selectively or use Git LFS)
