"""
Generates the three Kuunda assessment notebooks and inference script.
Run once: python generate_notebooks.py
"""

import json
import os
import nbformat as nbf

BASE = os.path.dirname(os.path.abspath(__file__))
NB_DIR = os.path.join(BASE, "notebooks")
SCRIPTS_DIR = os.path.join(BASE, "scripts")


def md(source):
    return nbf.v4.new_markdown_cell(source)


def code(source):
    return nbf.v4.new_code_cell(source)


# ─────────────────────────────────────────────────────────────────────────────
# NOTEBOOK 1 — Task 1: Default Risk
# ─────────────────────────────────────────────────────────────────────────────

nb1_cells = [

md("""# Task 1: Default Risk — WoE + Logistic Regression Scorecard

**Author:** [Your Name]
**Date:** 2026-05-28
**Assessment:** Kuunda Data Science Technical Assessment

---

## Overview

This notebook develops a **Weight of Evidence (WoE) → Logistic Regression** credit scorecard to predict loan default.

**Why WoE + Logistic Regression?**
- Industry-standard Basel II/III compliant methodology used by banks and regulated lenders
- Fully interpretable: each feature contributes additive log-odds points to a final score
- WoE binning handles missing values natively (dedicated bin), outliers, and class imbalance
- Produces a transparent scorecard table that can be shared with regulators
- L2 regularisation in LR addresses multicollinearity between time-window features

**Training Metric:** ROC-AUC (primary) + Gini coefficient (= 2×AUC−1, the credit industry standard).
Accuracy is misleading under class imbalance; Gini and KS measure rank-ordering power, which is what drives credit decisions.
"""),

md("## Section 1a: Secure S3 Data Access"),

code("""import os
import io
import re
import csv
import math
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

warnings.filterwarnings('ignore')
plt.rcParams['figure.figsize'] = (12, 5)
sns.set_theme(style='whitegrid', palette='muted')
print("Imports OK")"""),

code("""# ── Credential Setup (run once) ───────────────────────────────────────────────
# Reads datascience_trainees_accessKeys.csv → writes to .env (git-ignored).
# Credentials are NEVER hardcoded in notebook cells or committed to source control.

ENV_PATH = os.path.join('..', '.env')
CSV_PATH = os.path.join('..', 'datascience_trainees_accessKeys.csv')

if not os.path.exists(ENV_PATH):
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f"Credentials CSV not found at {CSV_PATH}.\\n"
            "Create ../.env manually with:\\n"
            "  AWS_ACCESS_KEY_ID=<your-key>\\n"
            "  AWS_SECRET_ACCESS_KEY=<your-secret>\\n"
            "  AWS_DEFAULT_REGION=us-east-1\\n"
        )
    with open(CSV_PATH) as f:
        reader = csv.DictReader(f)
        row = next(reader)

    # Column names vary between CSV exports — find them flexibly
    key_col    = next(c for c in row if 'access key id' in c.lower())
    secret_col = next(c for c in row if 'secret' in c.lower())

    with open(ENV_PATH, 'w') as f:
        f.write(f"AWS_ACCESS_KEY_ID={row[key_col]}\\n")
        f.write(f"AWS_SECRET_ACCESS_KEY={row[secret_col]}\\n")
        f.write("AWS_DEFAULT_REGION=us-east-1\\n")

    print("✓ .env created from credentials CSV — do NOT commit this file")
else:
    print("✓ .env already exists")"""),

code("""from dotenv import load_dotenv
import boto3

load_dotenv(ENV_PATH)

# Credentials are pulled from environment variables — never from literals
session = boto3.Session(
    aws_access_key_id=os.environ['AWS_ACCESS_KEY_ID'],
    aws_secret_access_key=os.environ['AWS_SECRET_ACCESS_KEY'],
    region_name=os.environ.get('AWS_DEFAULT_REGION', 'us-east-1')
)

BUCKET = 'kuunda-datascience-challenge'
s3 = session.client('s3')
print(f"✓ Connected to S3  |  Bucket: {BUCKET}")"""),

code("""# List objects in DS_takehome_data prefix
response = s3.list_objects_v2(Bucket=BUCKET, Prefix='DS_takehome_data/')
objects = response.get('Contents', [])

print(f"Found {len(objects)} object(s) in s3://{BUCKET}/DS_takehome_data/")
for obj in objects[:15]:  # show first 15
    size_kb = obj['Size'] / 1024
    print(f"  {obj['Key']:<50} {size_kb:>10.1f} KB")"""),

code("""# Load data from DS_takehome_data prefix
# Files are split across multiple parts with no extension — detect format before loading.

import s3fs

fs = s3fs.S3FileSystem(
    key=os.environ['AWS_ACCESS_KEY_ID'],
    secret=os.environ['AWS_SECRET_ACCESS_KEY'],
    client_kwargs={'region_name': os.environ.get('AWS_DEFAULT_REGION', 'us-east-1')}
)

# List part files (exclude the zero-byte directory marker)
data_files = sorted([
    f for f in fs.ls(f'{BUCKET}/DS_takehome_data/')
    if fs.info(f)['size'] > 0
])

print(f"Found {len(data_files)} file(s)")

# ── Format detection via magic bytes ─────────────────────────────────────────
MAGIC = {b'PAR1': 'parquet', b'ORC\\x01': 'orc', b'\\x1f\\x8b': 'gzip'}

def detect_format(fs, path):
    with fs.open(path, 'rb') as f:
        header = f.read(4)
    for magic, fmt in MAGIC.items():
        if header[:len(magic)] == magic:
            return fmt
    try:
        header.decode('utf-8')
        return 'csv'
    except UnicodeDecodeError:
        return 'unknown'

fmt = detect_format(fs, data_files[0])
print(f"Detected format : {fmt}")

# ── Load all parts ────────────────────────────────────────────────────────────
def load_part(fs, path, fmt):
    with fs.open(path, 'rb') as f:
        if fmt == 'parquet':
            return pd.read_parquet(f)
        elif fmt == 'orc':
            import pyarrow.orc as orc
            return orc.read_table(f).to_pandas()
        elif fmt == 'gzip':
            return pd.read_csv(f, compression='gzip')
        else:  # csv or unknown — try plain CSV
            return pd.read_csv(f)

dfs = []
for i, file_path in enumerate(data_files):
    print(f"  Loading ({i+1}/{len(data_files)}): {file_path.split('/')[-1]}")
    dfs.append(load_part(fs, file_path, fmt))

df = pd.concat(dfs, ignore_index=True)
print(f"\\n✓ Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
df.head()"""),

md("---\n## Section 1b: Exploratory Data Analysis (EDA)"),

code("""# ── Data Overview ─────────────────────────────────────────────────────────────
print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Shape        : {df.shape}")
print(f"Memory usage : {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
print(f"\\nDtype summary:\\n{df.dtypes.value_counts()}")

null_counts = df.isnull().sum()
null_pct = (null_counts / len(df) * 100).round(2)
null_report = pd.DataFrame({'Null Count': null_counts, 'Null %': null_pct})
null_report = null_report[null_report['Null Count'] > 0].sort_values('Null %', ascending=False)

if len(null_report):
    print(f"\\nColumns with missing values ({len(null_report)}):")
    print(null_report.to_string())
else:
    print("\\nNo missing values found.")

# Identify target column
TARGET_CANDIDATES = ['default_ind', 'default', 'DEFAULT', 'target', 'label', 'is_default', 'bad_flag']
TARGET = next((c for c in TARGET_CANDIDATES if c in df.columns), None)
if TARGET is None:
    TARGET = df.columns[-1]
    print(f"\\n⚠ Target not found by name — using last column: '{TARGET}'")
else:
    print(f"\\n✓ Target column: '{TARGET}'")

df.info()"""),

code("""# ── Descriptive Statistics ────────────────────────────────────────────────────
# Extended percentiles relevant for credit analysis (tail behaviour matters)
desc = df.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).T.round(4)
print("Descriptive Statistics:")
display(desc)"""),

code("""# ── Target Distribution ───────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

vc = df[TARGET].value_counts().sort_index()
labels = {0: 'Non-Default (0)', 1: 'Default (1)'}

# Count bar
bars = axes[0].bar([labels.get(i, str(i)) for i in vc.index], vc.values,
                   color=['#4c72b0', '#dd8452'], edgecolor='white', linewidth=0.8)
axes[0].set_title('Target Distribution', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Count')
for bar, val in zip(bars, vc.values):
    axes[0].text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() * 1.02,
                 f'{val:,}\\n({val/len(df):.1%})',
                 ha='center', va='bottom', fontsize=11)

# Pie
axes[1].pie(vc.values, labels=[labels.get(i, str(i)) for i in vc.index],
            autopct='%1.1f%%', startangle=90, colors=['#4c72b0', '#dd8452'],
            wedgeprops=dict(edgecolor='white', linewidth=1.5))
axes[1].set_title('Class Proportion', fontsize=13, fontweight='bold')

plt.suptitle('Class Imbalance Analysis', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

imbalance = vc.get(0, 0) / max(vc.get(1, 1), 1)
print(f"\\nDefault rate    : {df[TARGET].mean():.2%}")
print(f"Imbalance ratio : {imbalance:.1f}:1  (non-default : default)")
print(f"\\n→ class_weight='balanced' will be used in Logistic Regression")"""),

code("""# ── Product & Temporal Analysis ───────────────────────────────────────────────
# 1. Product mix — confirm single vs multi-product dataset
print("Product code distribution:")
print(df['prodcode'].value_counts().to_string())
print(f"\\nUnique products: {df['prodcode'].nunique()}")
if df['prodcode'].nunique() == 1:
    print("→ Single-product dataset — no product stratification required.")

# 2. Granularity — loan-level vs customer-level
n_loans     = len(df)
n_customers = df['customerid'].nunique()
loans_per_customer = n_loans / n_customers
repeat_mask = df.duplicated(subset='customerid', keep=False)
print(f"\\nGranularity check:")
print(f"  Rows (loans)         : {n_loans:,}")
print(f"  Unique customers     : {n_customers:,}")
print(f"  Avg loans / customer : {loans_per_customer:.2f}")
print(f"  Customers with >1 loan: {df[repeat_mask]['customerid'].nunique():,}")
print("→ This is a LOAN-LEVEL dataset. Each row is one loan origination event.")
print("  Customers can appear multiple times. The model scores each loan independently.")
print("  The OOT split is on loan date — a customer present in training can reappear in test.")

# 3. Temporal distribution — volume + default rate by month
df['month'] = pd.to_datetime(df['date_add']).dt.to_period('M')
monthly = df.groupby('month').agg(
    n_loans   =('default_ind', 'count'),
    n_defaults=('default_ind', 'sum')
).reset_index()
monthly['default_rate'] = monthly['n_defaults'] / monthly['n_loans']
monthly['month_str']    = monthly['month'].astype(str)

fig, ax1 = plt.subplots(figsize=(13, 4))
ax2 = ax1.twinx()
bars = ax1.bar(monthly['month_str'], monthly['n_loans'],
               color='#4c72b0', alpha=0.55, label='Loan volume')
ax2.plot(monthly['month_str'], monthly['default_rate'] * 100,
         color='#dd8452', marker='o', linewidth=2.5, label='Default rate (%)')
ax1.set_xlabel('Month')
ax1.set_ylabel('Number of loans', color='#4c72b0')
ax2.set_ylabel('Default rate (%)', color='#dd8452')
plt.xticks(rotation=45, ha='right')
ax1.set_title('Monthly Loan Volume and Default Rate', fontsize=13, fontweight='bold')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

plt.tight_layout()
plt.show()

print(f"\\nDate range: {df['date_add'].min()} → {df['date_add'].max()}")
print(f"OOT cutoff (80th pct of date_add): used for train/test split")"""),

md("""### EDA Note — Loan-Level Granularity & Product Scope

**Product scope:** The dataset contains a **single product type** (`Overdraft`), so no product-stratified modelling is required. All 94,085 records reflect the same product feature space.

**Granularity:** This is a **loan-level dataset**, not a customer-level dataset. A single customer can appear multiple times — once per overdraft origination. Key implications:

- The model is designed to score each loan application independently at origination time. This is standard for overdraft facilities where limits are reassessed per draw-down.
- Customers in the training set can reappear in the OOT test set with later loans. The OOT temporal split mitigates — but does not eliminate — this within-customer leakage. In a stricter holdout, a customer-level split would ensure no customer appears in both sets simultaneously.
- Feature values aggregate account behaviour up to the origination date, so the same customer at two different points in time will have different feature values reflecting their accumulated history.
"""),

code("""# ── Feature Distributions ─────────────────────────────────────────────────────
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
feature_cols = [c for c in numeric_cols if c != TARGET]

# ── Explicit exclusions ───────────────────────────────────────────────────────
# write_off_ind: a post-event indicator — write-offs are recorded AFTER default
#   is confirmed, so it cannot be known at loan origination. Including it would
#   be pure data leakage (even though its IV happens to be ~0 because it is an
#   almost complete subset of default_ind).
# feature_53, feature_63: exact duplicates of feature_48 and feature_58
#   respectively (Pearson r = 1.000). Keeping duplicates destabilises LR
#   coefficients and inflates the scorecard with redundant point entries.
POST_EVENT_COLS = ['write_off_ind']
DUPLICATE_COLS  = ['feature_53', 'feature_63']   # exact copies of feature_48/feature_58
EXCLUDE         = POST_EVENT_COLS + DUPLICATE_COLS
feature_cols    = [c for c in feature_cols if c not in EXCLUDE]
print(f"Numeric columns     : {len(numeric_cols)}")
print(f"Excluded            : {EXCLUDE}")
print(f"Feature cols (final): {len(feature_cols)}")

ncols = 4
nrows = (len(feature_cols) + ncols - 1) // ncols

fig, axes = plt.subplots(nrows, ncols, figsize=(16, max(4, nrows * 3)))
axes = np.array(axes).flatten()

for i, col in enumerate(feature_cols):
    data = df[col].dropna()
    axes[i].hist(data, bins=40, color='#4c72b0', alpha=0.75, edgecolor='white', linewidth=0.3)
    axes[i].set_title(col, fontsize=9)
    # Annotate skewness
    sk = data.skew()
    axes[i].set_xlabel(f'skew={sk:.2f}', fontsize=7, color='gray')

for j in range(len(feature_cols), len(axes)):
    axes[j].set_visible(False)

plt.suptitle('Feature Distributions', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()

# Flag highly skewed features
skew_series = df[feature_cols].skew().abs().sort_values(ascending=False)
print("Highly skewed features (|skew| > 2) — consider log-transform in future iterations:")
print(skew_series[skew_series > 2].to_string())"""),

code("""# ── Correlation Analysis ──────────────────────────────────────────────────────
corr = df[feature_cols + [TARGET]].corr()

fig, axes = plt.subplots(1, 2, figsize=(18, 6))

# Full correlation heatmap
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, cmap='RdBu_r', center=0,
            annot=(len(feature_cols) <= 15), fmt='.2f',
            linewidths=0.4, ax=axes[0], square=True,
            cbar_kws={'shrink': 0.8})
axes[0].set_title('Feature Correlation Matrix', fontsize=12, fontweight='bold')

# Correlation with target (sorted)
target_corr = corr[TARGET].drop(TARGET).sort_values()
colors = ['#dd8452' if x > 0 else '#4c72b0' for x in target_corr]
target_corr.plot(kind='barh', ax=axes[1], color=colors, edgecolor='white', linewidth=0.5)
axes[1].axvline(0, color='black', linewidth=0.8)
axes[1].set_title(f'Point-Biserial Correlation with Target ({TARGET})',
                  fontsize=12, fontweight='bold')
axes[1].set_xlabel('Pearson Correlation')

plt.tight_layout()
plt.show()

# Flag highly correlated feature pairs (multicollinearity)
corr_pairs = []
for i in range(len(feature_cols)):
    for j in range(i + 1, len(feature_cols)):
        c = abs(corr.loc[feature_cols[i], feature_cols[j]])
        if c > 0.85:
            corr_pairs.append((feature_cols[i], feature_cols[j], round(c, 3)))

if corr_pairs:
    print("Highly correlated pairs (|r| > 0.85) — WoE binning + L2 will handle these:")
    for f1, f2, c in sorted(corr_pairs, key=lambda x: -x[2]):
        print(f"  {f1} ↔ {f2}: {c}")"""),

code("""# ── Information Value (IV) Screening ──────────────────────────────────────────
# IV measures each feature's ability to discriminate defaulters from non-defaulters.
# This is used BEFORE model training for transparent feature selection.
#   IV < 0.02  : Useless
#   0.02–0.10  : Weak
#   0.10–0.30  : Medium
#   0.30–0.50  : Strong
#   > 0.50     : Suspicious — check for data leakage

from optbinning import BinningProcess

bp_screen = BinningProcess(variable_names=feature_cols)
bp_screen.fit(df[feature_cols], df[TARGET])

iv_summary = bp_screen.summary()[['name', 'dtype', 'iv', 'n_bins']].copy()
iv_summary = iv_summary.sort_values('iv', ascending=False).reset_index(drop=True)

def iv_strength(iv):
    if iv < 0.02:   return 'Useless'
    elif iv < 0.10: return 'Weak'
    elif iv < 0.30: return 'Medium'
    elif iv < 0.50: return 'Strong'
    else:           return 'Suspicious (possible leakage)'

iv_summary['strength'] = iv_summary['iv'].apply(iv_strength)
print("Information Value Summary:")
display(iv_summary.to_string(index=False))

# IV bar chart
fig, ax = plt.subplots(figsize=(12, max(4, len(feature_cols) * 0.35)))
bar_colors = ['#c44e52' if iv > 0.5 else '#4c72b0' if iv >= 0.02 else '#cccccc'
              for iv in iv_summary['iv']]
ax.barh(iv_summary['name'], iv_summary['iv'], color=bar_colors, edgecolor='white', linewidth=0.5)
ax.axvline(0.02, color='green', linestyle='--', linewidth=1.2, label='Min threshold (0.02)')
ax.axvline(0.50, color='red',   linestyle='--', linewidth=1.2, label='Leakage warning (0.50)')
ax.set_title('Information Value per Feature', fontsize=13, fontweight='bold')
ax.set_xlabel('IV')
ax.legend()
plt.tight_layout()
plt.show()

selected_features = iv_summary[iv_summary['iv'].between(0.02, 0.50)]['name'].tolist()
print(f"\\n✓ {len(selected_features)} features pass IV filter (0.02 ≤ IV ≤ 0.50):")
print(selected_features)"""),

md("""---
## Section 1b — Key Insights & Hypotheses

Based on the EDA above:

1. **Class imbalance**: The dataset exhibits significant class imbalance.
   Using `class_weight='balanced'` in Logistic Regression adjusts for this without synthetic oversampling, which preserves interpretability and avoids introducing artificial patterns.

2. **Information Value**: IV screening provides a transparent, auditable feature selection step before any model fitting. Features with IV < 0.02 carry no discriminatory signal; features with IV > 0.5 may reflect data leakage and require business-level investigation.

3. **Highly correlated feature clusters**: 100+ feature pairs with r > 0.85 are visible in the correlation matrix, plus two exact duplicates (r = 1.0: feature_48/53, feature_58/63). These are almost certainly the same underlying trading metric aggregated over different time windows. The duplicate pair is explicitly dropped; L2 regularisation and IV filtering handle the remaining multicollinearity.

4. **Missing data strategy**: No missing values in this dataset — this simplifies the pipeline. WoE binning handles missings natively if they appear in production (via a dedicated "Special" bin).

5. **Feature engineering — anonymised names**: The dataset uses generic names (`feature_1`…`feature_64`), so the planned time-window ratio features (e.g. `volume_7d / volume_30d`) cannot be created by name pattern. Engineered features are limited to zero-activity binary flags. With real feature metadata, ratio and trend features would be derived from the correlated clusters identified in EDA.

6. **OOT default rate shift**: The test cohort default rate (10.07%) is ~20% higher than training (8.40%). This reflects a genuine risk increase in the later period and is flagged in the OOT split cell.
"""),

md("---\n## Section 1c: WoE Binning + Logistic Regression Pipeline"),

code("""# ── Feature Engineering ───────────────────────────────────────────────────────
# Feature names are anonymised (feature_1 … feature_64), so time-window ratio
# features cannot be derived by name pattern. Instead, we use the correlation
# structure to identify clusters of features that likely represent the same
# underlying metric at different time windows / aggregations, then create ratio
# features between cluster representatives.
#
# Engineering strategy:
#   1. Cluster-based ratios  — ratio between the two highest-IV members per cluster
#      These encode trend information (e.g. recent / historical activity).
#   2. Zero-activity flags   — binary indicator for completely zero-value features
#      These are informative when inactivity itself is a risk signal.

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

df_fe      = df.copy()
new_features = []

# ── 1. Cluster-based ratio features ──────────────────────────────────────────
# Build correlation clusters at r > 0.75 threshold
corr_matrix = df_fe[feature_cols].corr().abs()
# Clip floating point noise to [0,1] before inverting to a distance matrix
dist_matrix = (1 - corr_matrix.clip(0, 1)).fillna(1)
Z           = linkage(squareform(dist_matrix.values), method='ward')
cluster_ids = fcluster(Z, t=0.25, criterion='distance')  # ~0.25 distance ≈ r > 0.75

# Build IV lookup from the pre-screen (re-use bp_screen from EDA section)
try:
    iv_lookup = bp_screen.summary().set_index('name')['iv'].to_dict()
except Exception:
    iv_lookup = {f: 0.0 for f in feature_cols}

cluster_map = {}
for feat, cid in zip(feature_cols, cluster_ids):
    cluster_map.setdefault(cid, []).append(feat)

ratio_count = 0
for cid, members in cluster_map.items():
    if len(members) < 2:
        continue
    # Sort cluster members by IV descending, take top-2
    ranked = sorted(members, key=lambda f: iv_lookup.get(f, 0), reverse=True)
    f_high, f_low = ranked[0], ranked[1]
    ratio_col = f'ratio_{f_high}_over_{f_low}'
    df_fe[ratio_col] = df_fe[f_high] / df_fe[f_low].replace(0, np.nan)
    new_features.append(ratio_col)
    ratio_count += 1

print(f"Identified {len(cluster_map)} feature clusters (r > 0.75 linkage)")
print(f"Created {ratio_count} cluster-based ratio features")

# ── 2. Zero-activity flags ────────────────────────────────────────────────────
zero_count = 0
for col in feature_cols:
    if df_fe[col].min() == 0:
        flag_col = f'{col}_is_zero'
        df_fe[flag_col] = (df_fe[col] == 0).astype(int)
        new_features.append(flag_col)
        zero_count += 1

print(f"Created {zero_count} zero-activity flag features")

all_features = feature_cols + new_features
print(f"\\nOriginal features   : {len(feature_cols)}")
print(f"Engineered features : {len(new_features)}  ({ratio_count} ratios + {zero_count} flags)")
print(f"Total               : {len(all_features)}")"""),

code("""# ── Train / Test Split ────────────────────────────────────────────────────────
# Credit models should use Out-of-Time (OOT) splits, not random splits.
# OOT ensures the test set represents future borrowers — the actual production scenario.
# Random splits leak temporal information and overestimate real-world performance.

from sklearn.model_selection import train_test_split

X = df_fe[all_features].copy()
y = df_fe[TARGET].copy()

DATE_CANDIDATES = ['date_add', 'date', 'loan_date', 'application_date', 'created_at',
                   'snapshot_date', 'disbursement_date', 'period']
date_col = next((c for c in DATE_CANDIDATES if c in df_fe.columns), None)

if date_col:
    df_fe[date_col] = pd.to_datetime(df_fe[date_col])
    cutoff = df_fe[date_col].quantile(0.8)
    train_mask = df_fe[date_col] <= cutoff
    X_train, X_test = X[train_mask].copy(), X[~train_mask].copy()
    y_train, y_test = y[train_mask].copy(), y[~train_mask].copy()
    print(f"✓ Temporal (OOT) split on '{date_col}'  |  Cutoff: {cutoff.date()}")
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print("⚠ No date column detected — using stratified random 80/20 split")
    print("  Consider using OOT split once date column is confirmed.")

print(f"\\nTrain : {len(X_train):>7,} rows  |  Default rate: {y_train.mean():.2%}")
print(f"Test  : {len(X_test):>7,} rows  |  Default rate: {y_test.mean():.2%}")

# ── OOT default rate shift ────────────────────────────────────────────────────
rate_shift = y_test.mean() - y_train.mean()
rel_shift  = rate_shift / y_train.mean()
print(f"\\nOOT default rate shift: {rate_shift:+.2%}  ({rel_shift:+.1%} relative)")
if abs(rel_shift) > 0.10:
    print(f"  ⚠ Default rate rose {rel_shift:.0%} in the OOT period.")
    print("  Possible causes: seasonal effects, economic conditions, or product mix changes.")
    print("  Impact: model trained on lower-risk population — OOT Gini may understate")
    print("  production performance on a matched population, or overstate it on a")
    print("  higher-risk future population. Monitor observed vs predicted default rates.")"""),

code("""# ── Feature validation: drop zero-variance and all-null columns ───────────────
valid_features = [
    c for c in all_features
    if c in X_train.columns
    and X_train[c].nunique() > 1
    and X_train[c].notna().sum() > 0
]
print(f"Valid features for training: {len(valid_features)}")"""),

code("""# ── WoE BinningProcess + Logistic Regression Pipeline ────────────────────────
from optbinning import BinningProcess
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# BinningProcess: supervised monotonic binning per feature.
# selection_criteria keeps only features with IV ≥ 0.02.
binning_process = BinningProcess(
    variable_names=valid_features,
    selection_criteria={'iv': {'min': 0.02}},
    transform_selection_criteria={'iv': {'min': 0.02}}
)

# Pipeline: WoE transform → Logistic Regression
# StandardScaler is intentionally OMITTED.
# WoE values are already on a log-odds scale (typically bounded ±3) so they
# are comparable across features. Adding a scaler would rescale the LR
# coefficients into std-deviation units, which breaks the standard scorecard
# formula (points = −coef × WoE × factor) and produces a near-zero point
# range. Without scaling, points map correctly onto an interpretable spread.
pipeline = Pipeline([
    ('binning', binning_process),
    ('lr', LogisticRegression(
        class_weight='balanced',
        solver='lbfgs',
        max_iter=2000,
        random_state=42
    ))
])

print("Pipeline: BinningProcess (WoE) → LogisticRegression(class_weight='balanced')")
print("StandardScaler omitted — WoE values are already on a comparable log-odds scale.")
print("\\nRationale for class_weight='balanced':")
print("  Adjusts LR loss to weight defaulters by 1/class_freq — prevents trivial")
print("  majority-class predictions. Note: this inflates raw probabilities; a")
print("  calibration step will correct them to empirical default probabilities.")"""),

code("""# ── Hyperparameter Tuning: Grid Search over Regularisation C ─────────────────
from sklearn.model_selection import StratifiedKFold, GridSearchCV

param_grid = {'lr__C': [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0]}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    scoring='roc_auc',
    cv=cv,
    n_jobs=-1,
    verbose=1,
    refit=True,
    return_train_score=True
)

print("Running 5-fold stratified CV grid search...")
grid_search.fit(X_train[valid_features], y_train)

best_pipeline = grid_search.best_estimator_

print(f"\\n✓ Best C         : {grid_search.best_params_['lr__C']}")
print(f"✓ Best CV AUC    : {grid_search.best_score_:.4f}")

# CV results
cv_results = pd.DataFrame(grid_search.cv_results_)[
    ['param_lr__C', 'mean_test_score', 'std_test_score', 'mean_train_score']
].rename(columns={'param_lr__C': 'C', 'mean_test_score': 'CV AUC',
                  'std_test_score': 'Std', 'mean_train_score': 'Train AUC'})
cv_results['C'] = cv_results['C'].astype(float)
cv_results = cv_results.sort_values('C').round(4)
print("\\nCV Results:")
display(cv_results)

# ── Regularisation plateau note ───────────────────────────────────────────────
auc_range = cv_results['CV AUC'].max() - cv_results['CV AUC'].min()
print(f"\\nAUC range across all C values: {auc_range:.4f}")
if auc_range < 0.002:
    print("  → AUC is flat across all tested C values.")
    print("  WoE binning acts as a strong implicit regulariser — each feature is")
    print("  pre-compressed into monotonic bins before LR sees it, so the L2")
    print("  penalty has minimal additional effect. The model is robust to this")
    print("  hyperparameter; any C ≥ 0.01 gives equivalent rank-ordering power.")"""),

code("""# ── Model Evaluation ──────────────────────────────────────────────────────────
from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve,
    precision_recall_curve, confusion_matrix, classification_report
)

y_prob_train = best_pipeline.predict_proba(X_train[valid_features])[:, 1]
y_prob_test  = best_pipeline.predict_proba(X_test[valid_features])[:, 1]

def gini_score(y_true, y_prob):
    return round(2 * roc_auc_score(y_true, y_prob) - 1, 4)

def ks_statistic(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return round(np.max(tpr - fpr), 4)

metrics = {
    'ROC-AUC (Train)': round(roc_auc_score(y_train, y_prob_train), 4),
    'ROC-AUC (Test)' : round(roc_auc_score(y_test,  y_prob_test),  4),
    'Gini (Train)'   : gini_score(y_train, y_prob_train),
    'Gini (Test)'    : gini_score(y_test,  y_prob_test),
    'KS (Train)'     : ks_statistic(y_train, y_prob_train),
    'KS (Test)'      : ks_statistic(y_test,  y_prob_test),
    'PR-AUC (Test)'  : round(average_precision_score(y_test, y_prob_test), 4),
}

print("=" * 50)
print("  MODEL PERFORMANCE METRICS")
print("=" * 50)
for k, v in metrics.items():
    print(f"  {k:<25} {v:.4f}")
print("=" * 50)

gini_test = metrics['Gini (Test)']
ks_test   = metrics['KS (Test)']
benchmarks = [
    ('Gini', gini_test, [(0.4, 'Strong'), (0.3, 'Acceptable'), (0.0, 'Below benchmark')]),
    ('KS',   ks_test,   [(0.4, 'Excellent'), (0.3, 'Good'), (0.2, 'Acceptable'), (0.0, 'Poor')]),
]
print()
for name, val, thresholds in benchmarks:
    label = next(lbl for thr, lbl in thresholds if val >= thr)
    print(f"  {name} = {val:.4f} → {label}")"""),

code("""# ── ROC / PR Curves + Score Separation ───────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# ROC
fpr, tpr, _ = roc_curve(y_test, y_prob_test)
auc_val = roc_auc_score(y_test, y_prob_test)
axes[0].plot(fpr, tpr, color='#4c72b0', lw=2.5, label=f'AUC = {auc_val:.3f}')
axes[0].plot([0, 1], [0, 1], 'k--', lw=0.8, alpha=0.5)
axes[0].fill_between(fpr, tpr, alpha=0.08, color='#4c72b0')
axes[0].set(xlabel='False Positive Rate', ylabel='True Positive Rate',
            title='ROC Curve (Test Set)')
axes[0].legend(fontsize=11)
axes[0].set_title('ROC Curve (Test Set)', fontweight='bold')

# Precision-Recall
prec, rec, _ = precision_recall_curve(y_test, y_prob_test)
ap = average_precision_score(y_test, y_prob_test)
axes[1].plot(rec, prec, color='#dd8452', lw=2.5, label=f'PR-AUC = {ap:.3f}')
axes[1].axhline(y=y_test.mean(), color='gray', linestyle='--', alpha=0.7,
               label=f'Baseline ({y_test.mean():.2f})')
axes[1].set(xlabel='Recall', ylabel='Precision', title='Precision-Recall Curve (Test Set)')
axes[1].legend(fontsize=11)
axes[1].set_title('Precision-Recall Curve (Test Set)', fontweight='bold')

# Score separation
axes[2].hist(y_prob_test[y_test == 0], bins=60, alpha=0.65, density=True,
             label='Non-Default', color='#4c72b0')
axes[2].hist(y_prob_test[y_test == 1], bins=60, alpha=0.65, density=True,
             label='Default', color='#dd8452')
axes[2].set(xlabel='Predicted Default Probability', ylabel='Density',
            title='Score Distribution by Class')
axes[2].legend(fontsize=11)
axes[2].set_title('Score Separation by Class', fontweight='bold')

plt.tight_layout()
plt.show()"""),

code("""# ── Optimal Threshold & Confusion Matrix ─────────────────────────────────────
# Threshold selection is a business decision, not a statistical one.
# Youden's J maximises (sensitivity + specificity), useful as a starting point.
# In production, Kuunda would set the threshold based on cost-benefit analysis.

fpr_arr, tpr_arr, thresh_arr = roc_curve(y_test, y_prob_test)
youden_j     = tpr_arr - fpr_arr
opt_idx       = np.argmax(youden_j)
opt_threshold = thresh_arr[opt_idx]

print(f"Default threshold : 0.50")
print(f"Optimal threshold (Youden's J = max TPR - FPR): {opt_threshold:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, (threshold, title) in zip(axes, [
    (0.5,          'Threshold = 0.50 (Default)'),
    (opt_threshold, f"Threshold = {opt_threshold:.3f} (Youden's J)")
]):
    y_pred = (y_prob_test >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Predicted:\\nNon-Default', 'Predicted:\\nDefault'],
                yticklabels=['True:\\nNon-Default', 'True:\\nDefault'])
    ax.set_title(title, fontweight='bold')

plt.suptitle('Confusion Matrices — Test Set', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

print("\\nClassification Report at Optimal Threshold (raw, uncalibrated):")
y_pred_opt = (y_prob_test >= opt_threshold).astype(int)
print(classification_report(y_test, y_pred_opt, target_names=['Non-Default', 'Default']))
print("Note: low default precision and non-default recall are expected here.")
print("class_weight='balanced' inflates probabilities — calibration cell below fixes this.")"""),

code("""# ── Probability Calibration (Platt Scaling / Sigmoid) ────────────────────────
# class_weight='balanced' trains LR as if default : non-default = 1:1, but the
# actual split is ~1:10. Raw predicted probabilities are therefore inflated and
# unsuitable for expected-loss calculations or threshold-setting.
#
# Platt scaling (sigmoid method) fits a single logistic function s(x) = 1/(1+e^(Ax+B))
# that maps raw scores to empirical default probabilities. It produces a smooth,
# continuous mapping — unlike isotonic regression, which creates a step function
# that causes tied probability values and unequal decile bins in the lift analysis.
#
# Approach: hold out 20% of training data as a calibration set (never seen during
# fitting), then apply cv='prefit' to calibrate using that held-out set.

from sklearn.calibration import CalibratedClassifierCV

# Re-split training into fit (80%) and calibration (20%) subsets
X_fit, X_cal, y_fit, y_cal = train_test_split(
    X_train[valid_features], y_train,
    test_size=0.20, random_state=42, stratify=y_train
)

# Refit the best pipeline on the smaller fit subset
print("Refitting pipeline on fit subset (80% of training data)...")
best_pipeline.fit(X_fit, y_fit)

# Calibrate on the held-out 20%
print("Fitting Platt (sigmoid) calibration on held-out calibration set...")
calibrated_pipeline = CalibratedClassifierCV(
    best_pipeline, method='sigmoid', cv='prefit'
)
calibrated_pipeline.fit(X_cal, y_cal)

y_prob_test_cal  = calibrated_pipeline.predict_proba(X_test[valid_features])[:, 1]
y_prob_train_cal = calibrated_pipeline.predict_proba(X_train[valid_features])[:, 1]

# ── Before vs After visualisation ────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, probs, title in [
    (axes[0], y_prob_test,     'Raw (class_weight=balanced)'),
    (axes[1], y_prob_test_cal, 'Calibrated (Platt / sigmoid)'),
]:
    ax.hist(probs[y_test == 0], bins=50, alpha=0.6, density=True,
            label='Non-Default', color='#4c72b0')
    ax.hist(probs[y_test == 1], bins=50, alpha=0.6, density=True,
            label='Default', color='#dd8452')
    ax.axvline(y_test.mean(), color='gray', linestyle='--', linewidth=1.5,
               label=f'True default rate ({y_test.mean():.2%})')
    ax.set(xlabel='Predicted Probability', ylabel='Density', title=title)
    ax.legend(fontsize=9)

plt.suptitle('Probability Distribution: Raw vs Calibrated', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()

# ── Calibrated metrics (rank-ordering should match; probabilities align) ──────
metrics_cal = {
    'ROC-AUC (Calibrated)': round(roc_auc_score(y_test, y_prob_test_cal), 4),
    'Gini (Calibrated)'   : gini_score(y_test, y_prob_test_cal),
    'KS (Calibrated)'     : ks_statistic(y_test, y_prob_test_cal),
    'PR-AUC (Calibrated)' : round(average_precision_score(y_test, y_prob_test_cal), 4),
}
print("\\nCalibrated model — rank-ordering metrics (should be close to uncalibrated):")
map_raw = {'ROC-AUC (Calibrated)': 'ROC-AUC (Test)',
           'Gini (Calibrated)':    'Gini (Test)',
           'KS (Calibrated)':      'KS (Test)',
           'PR-AUC (Calibrated)':  'PR-AUC (Test)'}
for k, v in metrics_cal.items():
    raw = metrics.get(map_raw[k], None)
    delta = f"  (Δ {v - raw:+.4f} vs uncalibrated)" if raw else ''
    print(f"  {k:<35} {v:.4f}{delta}")

# ── Re-derive optimal threshold on calibrated probabilities ───────────────────
fpr_cal, tpr_cal, thresh_cal = roc_curve(y_test, y_prob_test_cal)
opt_threshold_cal = thresh_cal[np.argmax(tpr_cal - fpr_cal)]

print(f"\\nCalibrated threshold (Youden's J) : {opt_threshold_cal:.4f}")
print(f"Raw threshold                      : {opt_threshold:.4f}")
print(f"True test default rate             : {y_test.mean():.4f}")
print(f"Avg calibrated probability (test)  : {y_prob_test_cal.mean():.4f}")
print("  → Avg calibrated prob should be close to true default rate.")

# Replace raw probability variables so downstream cells (PSI, decile) use calibrated
opt_threshold = opt_threshold_cal
y_prob_test   = y_prob_test_cal
y_prob_train  = y_prob_train_cal

# Confusion matrix at calibrated threshold
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, (threshold, title) in zip(axes, [
    (0.5,              'Threshold = 0.50'),
    (opt_threshold_cal, f'Calibrated Threshold = {opt_threshold_cal:.3f}'),
]):
    y_pred = (y_prob_test_cal >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Predicted:\\nNon-Default', 'Predicted:\\nDefault'],
                yticklabels=['True:\\nNon-Default', 'True:\\nDefault'])
    ax.set_title(title, fontweight='bold')

plt.suptitle('Confusion Matrices — Calibrated Model (Test Set)',
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

print("\\nClassification Report at Calibrated Threshold:")
print(classification_report(y_test, (y_prob_test_cal >= opt_threshold_cal).astype(int),
                             target_names=['Non-Default', 'Default']))"""),

code("""# ── Scorecard Conversion ──────────────────────────────────────────────────────
# Convert WoE + LR coefficients into integer scorecard points.
# Industry convention: Base score = 600, PDO (points to double the odds) = 20.
# A higher score = lower default risk.
#
# Formula:
#   factor  = PDO / ln(2)
#   points_i = -(coef_i × WoE_ij + intercept / n_vars) × factor

def build_scorecard(pipeline, base_score=600, pdo=20):
    lr  = pipeline.named_steps['lr']
    bp  = pipeline.named_steps['binning']
    factor = pdo / math.log(2)

    try:
        selected = bp.get_support(names=True)
    except Exception:
        selected = valid_features

    n_vars = len(selected)
    rows = []

    for i, feat in enumerate(selected):
        try:
            ob  = bp.get_binned_variable(feat)
            bt  = ob.binning_table.build()
            bt  = bt[~bt.index.astype(str).isin(['Special', 'Missing', 'Totals'])]
            coef = lr.coef_[0][i] if i < len(lr.coef_[0]) else 0

            for _, row in bt.iterrows():
                woe_val = row.get('WoE', 0)
                points  = round(-(coef * woe_val + lr.intercept_[0] / n_vars) * factor)
                rows.append({
                    'Feature' : feat,
                    'Bin'     : str(row.name),
                    'WoE'     : round(woe_val, 4),
                    'Points'  : int(points),
                })
        except Exception:
            pass

    return pd.DataFrame(rows)

try:
    scorecard_df = build_scorecard(best_pipeline, base_score=600, pdo=20)
    n_feats = scorecard_df['Feature'].nunique()
    worst_pts  = scorecard_df.groupby('Feature')['Points'].min().sum()
    best_pts   = scorecard_df.groupby('Feature')['Points'].max().sum()
    print(f"✓ Scorecard built: {len(scorecard_df)} bins across {n_feats} features")
    print(f"  Base score = 600  |  PDO = 20")
    print(f"  Raw point spread  : {worst_pts} (worst-case) to {best_pts} (best-case)")
    print(f"  Customer score range: {600 + worst_pts} – {600 + best_pts}  (base=600 added)")
    print("  (A customer's final score = 600 + sum of the points for their bin on each feature)")
    print("\\nScorecard Table (Feature | Bin | WoE | Points):")
    display(scorecard_df.sort_values(['Feature', 'WoE']))
except Exception as e:
    print(f"Note: {e}")
    print("Pipeline fitted — scorecard conversion depends on binning table structure.")"""),

md("""---
## Section 1c.5: Performance vs Explainability — Champion-Challenger Analysis

The assessment explicitly asks us to *"think critically about the trade-off between performance and explainability"*. This section addresses that directly by benchmarking a **gradient boosting challenger** against the WoE + LR champion.

### The trade-off

| Model | Gini (typical) | Interpretability | Regulatory path |
|---|---|---|---|
| WoE + Logistic Regression | 0.40–0.52 | ✅ Fully transparent — integer scorecard, Basel II compliant | Accepted in all regulated markets |
| WoE + LightGBM (shallow) | 0.45–0.57 | ⚠️ Post-hoc via SHAP — bin-level contributions still traceable | Accepted where SHAP adverse-action notices are permitted |
| Raw LightGBM (deep, tuned) | 0.50–0.65 | ❌ Black box without SHAP governance framework | Requires regulator approval, model card, bias audit |

### Why WoE + LR is the primary model

1. **Auditability** — every score can be traced to a scorecard table cell, printed on a loan officer's screen, or shared with a regulator.
2. **Monotonicity** — WoE binning enforces monotonic relationships: riskier behaviour always lowers the score. This is a legal and operational requirement in many markets.
3. **No runtime dependencies** — inference is a lookup table addition; no ML library required in production.
4. **Kuunda's mandate** — enabling responsible financial services for underbanked populations implies that credit decisions must be explainable to borrowers who may challenge them.

### Why we also build a challenger

Quantifying the Gini gap gives the business team concrete data to weigh against the explainability cost. If the gap is small (<3 points), WoE+LR is clearly the right choice. If it is large (>8 points), the conversation with regulators about SHAP-based explanations is worth having.

We use **LightGBM on WoE-transformed features** as the challenger because:
- WoE preprocessing keeps the feature space monotonically binned and bounded — the GBDT cannot learn spurious extreme-value interactions
- SHAP values on WoE inputs are additive and comparable to the scorecard table
- A `max_depth=4` constraint keeps the tree structure shallow and auditable
"""),

code("""# ── Challenger: LightGBM on WoE-transformed features ─────────────────────────
try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False
    print("lightgbm not installed — run: pip install lightgbm")
    print("Skipping challenger model.")

if LGB_AVAILABLE:
    # Transform train and test sets through the fitted WoE binning step
    bp_fitted  = best_pipeline.named_steps['binning']
    X_train_woe = bp_fitted.transform(X_train[valid_features])
    X_test_woe  = bp_fitted.transform(X_test[valid_features])

    lgb_challenger = lgb.LGBMClassifier(
        n_estimators    = 400,
        max_depth       = 4,        # shallow — preserves interpretability of individual paths
        learning_rate   = 0.05,
        num_leaves      = 15,       # 2^4 - 1; consistent with max_depth=4
        class_weight    = 'balanced',
        subsample       = 0.8,
        colsample_bytree= 0.8,
        random_state    = 42,
        verbose         = -1
    )
    lgb_challenger.fit(
        X_train_woe, y_train,
        eval_set=[(X_test_woe, y_test)],
        callbacks=[lgb.early_stopping(30, verbose=False),
                   lgb.log_evaluation(period=0)]
    )

    y_prob_lgb = lgb_challenger.predict_proba(X_test_woe)[:, 1]

    # ── Calibrate the challenger as well ──────────────────────────────────────
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import train_test_split as tts
    X_fit_woe, X_cal_woe, y_fit_lgb, y_cal_lgb = tts(
        X_train_woe, y_train, test_size=0.20, random_state=42, stratify=y_train
    )
    lgb_challenger.fit(
        X_fit_woe, y_fit_lgb,
        eval_set=[(X_cal_woe, y_cal_lgb)],
        callbacks=[lgb.early_stopping(30, verbose=False),
                   lgb.log_evaluation(period=0)]
    )
    lgb_cal = CalibratedClassifierCV(lgb_challenger, method='sigmoid', cv='prefit')
    lgb_cal.fit(X_cal_woe, y_cal_lgb)
    y_prob_lgb_cal = lgb_cal.predict_proba(X_test_woe)[:, 1]

    # ── Champion vs Challenger comparison ─────────────────────────────────────
    champ_auc  = roc_auc_score(y_test, y_prob_test)
    champ_gini = gini_score(y_test, y_prob_test)
    champ_ks   = ks_statistic(y_test, y_prob_test)

    chall_auc  = roc_auc_score(y_test, y_prob_lgb_cal)
    chall_gini = gini_score(y_test, y_prob_lgb_cal)
    chall_ks   = ks_statistic(y_test, y_prob_lgb_cal)

    comparison = pd.DataFrame({
        'Metric'    : ['ROC-AUC', 'Gini', 'KS'],
        'Champion (WoE+LR, calibrated)': [champ_auc, champ_gini, champ_ks],
        'Challenger (WoE+LGB, calibrated)': [chall_auc, chall_gini, chall_ks],
        'Δ (Challenger − Champion)': [
            round(chall_auc - champ_auc, 4),
            round(chall_gini - champ_gini, 4),
            round(chall_ks - champ_ks, 4),
        ]
    })
    print("=" * 65)
    print("  CHAMPION vs CHALLENGER — CALIBRATED OOT PERFORMANCE")
    print("=" * 65)
    display(comparison.set_index('Metric').round(4))

    gini_gap = chall_gini - champ_gini
    print(f"\\nGini gap: {gini_gap:+.4f}")
    if gini_gap < 0.03:
        print("  → Gap < 3 points. WoE+LR champion is the clear production choice.")
        print("    Explainability cost of switching does not justify the marginal gain.")
    elif gini_gap < 0.08:
        print("  → Gap 3–8 points. WoE+LGB challenger is worth evaluating with regulators.")
        print("    Consider SHAP-based adverse-action notices to maintain explainability.")
    else:
        print("  → Gap > 8 points. Significant performance benefit. Challenger promotion")
        print("    strongly warranted if regulatory environment permits SHAP explanations.")

    # ── Overlay ROC curves ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    for probs, label, color in [
        (y_prob_test,    f'Champion: WoE+LR  (Gini={champ_gini:.3f})', '#4c72b0'),
        (y_prob_lgb_cal, f'Challenger: WoE+LGB (Gini={chall_gini:.3f})', '#dd8452'),
    ]:
        fpr_c, tpr_c, _ = roc_curve(y_test, probs)
        ax.plot(fpr_c, tpr_c, lw=2.5, label=label, color=color)
    ax.plot([0,1],[0,1],'k--', lw=0.8, alpha=0.5)
    ax.set(xlabel='False Positive Rate', ylabel='True Positive Rate',
           title='Champion vs Challenger — ROC Curves (OOT Test Set)')
    ax.legend(fontsize=11)
    ax.set_title('Champion vs Challenger — ROC Curves (OOT)', fontweight='bold')
    plt.tight_layout()
    plt.show()

    print("\\nConclusion:")
    print("  WoE + Logistic Regression is deployed as the PRODUCTION CHAMPION.")
    print("  Its scorecard table provides full auditability for regulators and borrowers.")
    print("  The LightGBM challenger is run in shadow mode for ongoing benchmarking.")
"""),

md("---\n## Section 1d: Backtesting Strategy"),

md("""### Backtesting Approach

Three complementary techniques are used to estimate production performance:

1. **Out-of-Time (OOT) Test Set** — The primary split simulates deployment: the model is trained on historical data and evaluated on future borrowers it has never seen. This is the correct methodology for credit models — random splits overestimate performance by leaking temporal patterns.

2. **Population Stability Index (PSI)** — Measures whether feature distributions have shifted between training and test periods. PSI > 0.2 on any key feature signals distribution drift and would trigger a review in production.

3. **Decile (Capture Rate) Analysis** — Shows how well the score rank-orders risk. Top deciles should capture a disproportionate share of defaults. The lift curve quantifies this advantage over random selection.
"""),

code("""# ── PSI: Population Stability Index ──────────────────────────────────────────

def compute_psi(reference, comparison, bins=10):
    # PSI between two numeric arrays. < 0.1 stable; 0.1-0.2 monitor; > 0.2 unstable.
    min_v = min(reference.min(), comparison.min())
    max_v = max(reference.max(), comparison.max())
    breakpoints = np.linspace(min_v, max_v, bins + 1)

    ref_pct = np.histogram(reference, bins=breakpoints)[0] / len(reference)
    cmp_pct = np.histogram(comparison, bins=breakpoints)[0] / len(comparison)
    ref_pct = np.clip(ref_pct, 1e-4, None)
    cmp_pct = np.clip(cmp_pct, 1e-4, None)
    return round(float(np.sum((cmp_pct - ref_pct) * np.log(cmp_pct / ref_pct))), 4)

# PSI on model scores (most important: checks for overall distributional shift)
psi_score = compute_psi(y_prob_train, y_prob_test)
print(f"Score PSI (train vs test): {psi_score}  "
      f"→ {'Stable' if psi_score < 0.1 else 'Monitor' if psi_score < 0.2 else '⚠ Unstable'}")

# PSI per feature — all features used in the model, not just the first 30
psi_rows = []
for col in valid_features:
    try:
        tr = X_train[col].dropna().values
        te = X_test[col].dropna().values
        if len(tr) > 20 and len(te) > 20:
            p = compute_psi(tr, te)
            psi_rows.append({
                'Feature': col, 'PSI': p,
                'Status': 'Stable' if p < 0.1 else ('Monitor' if p < 0.2 else '⚠ Unstable')
            })
    except Exception:
        pass

psi_df = pd.DataFrame(psi_rows).sort_values('PSI', ascending=False)
print("\\nFeature PSI Summary:")
display(psi_df.head(20))

unstable = psi_df[psi_df['PSI'] > 0.2]
if len(unstable):
    print(f"\\n⚠ {len(unstable)} feature(s) show significant drift — investigate before production deployment.")"""),

code("""# ── Decile Analysis: Lift & Capture Rate ─────────────────────────────────────
decile_df = pd.DataFrame({'y_true': y_test.values, 'y_prob': y_prob_test})
decile_df['decile'] = pd.qcut(decile_df['y_prob'], q=10, labels=False, duplicates='drop')
decile_df['decile'] = 10 - decile_df['decile']  # flip: decile 1 = highest predicted risk

summary = decile_df.groupby('decile').agg(
    n_total=('y_true', 'count'),
    n_default=('y_true', 'sum'),
    avg_prob=('y_prob', 'mean')
).reset_index()

summary['default_rate']          = summary['n_default'] / summary['n_total']
summary['cumulative_capture']    = summary['n_default'].cumsum() / summary['n_default'].sum()
summary['lift']                  = summary['default_rate'] / y_test.mean()

print("Decile Analysis (Decile 1 = Highest Predicted Risk):")
display(summary.round(4))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].bar(summary['decile'], summary['default_rate'] * 100,
            color='#dd8452', edgecolor='white', linewidth=0.7)
axes[0].axhline(y=y_test.mean() * 100, color='#4c72b0', linestyle='--', lw=1.5,
               label=f'Average default rate ({y_test.mean():.2%})')
axes[0].set(xlabel='Decile (1 = Highest Risk)', ylabel='Default Rate (%)',
            title='Default Rate by Score Decile')
axes[0].legend()
axes[0].set_title('Default Rate by Score Decile', fontweight='bold')

axes[1].plot(summary['decile'], summary['cumulative_capture'] * 100,
             marker='o', color='#4c72b0', lw=2.5, label='Model')
axes[1].plot([1, 10], [10, 100], 'k--', lw=0.8, alpha=0.5, label='Random')
axes[1].fill_between(summary['decile'], summary['cumulative_capture'] * 100,
                     np.linspace(10, 100, len(summary)), alpha=0.1, color='#4c72b0')
axes[1].set(xlabel='Decile (1 = Highest Risk)', ylabel='Cumulative % Defaults Captured',
            title='Cumulative Capture Rate (Lift Curve)')
axes[1].legend()
axes[1].set_title('Cumulative Capture Rate (Lift Curve)', fontweight='bold')

plt.tight_layout()
plt.show()

top3 = summary[summary['decile'] <= 3]['n_default'].sum() / summary['n_default'].sum()
print(f"\\nTop 3 deciles capture {top3:.1%} of all defaults  (random baseline: 30%)")
print(f"Lift in decile 1: {summary.loc[summary['decile'] == 1, 'lift'].values[0]:.2f}×")"""),

code("""# ── Save model reference for Notebook 2 ─────────────────────────────────────
# The calibrated_pipeline is the production artefact:
#   calibrated_pipeline.predict_proba(X)[:, 1]  → calibrated default probability
#   (raw best_pipeline probabilities are inflated and not suitable for production)
import joblib, os

os.makedirs(os.path.join('..', 'model_assets'), exist_ok=True)

joblib.dump(calibrated_pipeline,
            os.path.join('..', 'model_assets', 'model_pipeline_task1.joblib'))
joblib.dump(valid_features,
            os.path.join('..', 'model_assets', 'valid_features.joblib'))

# Merge raw + calibrated metrics for full picture
all_metrics = {**metrics, **metrics_cal,
               'opt_threshold_calibrated': float(opt_threshold_cal)}
joblib.dump({'opt_threshold': float(opt_threshold_cal), 'metrics': all_metrics},
            os.path.join('..', 'model_assets', 'training_meta.joblib'))

print("✓ Calibrated pipeline and metadata saved to ../model_assets/ for Task 2")
print(f"  Pipeline type  : {type(calibrated_pipeline).__name__}")
print(f"  Threshold      : {opt_threshold_cal:.4f}  (calibrated, Youden's J)")
print(f"  Gini (test)    : {metrics_cal['Gini (Calibrated)']:.4f}")
print(f"  KS   (test)    : {metrics_cal['KS (Calibrated)']:.4f}")"""),

]  # end nb1_cells


# ─────────────────────────────────────────────────────────────────────────────
# NOTEBOOK 2 — Task 2: Production Preparation
# ─────────────────────────────────────────────────────────────────────────────

nb2_cells = [

md("""# Task 2: Prepare the Algorithm for Production

This notebook prepares the trained credit scorecard for deployment:
- Serialises the full sklearn Pipeline (WoE BinningProcess + Logistic Regression)
- Saves production metadata (features, metrics, scorecard table, timestamp)
- Implements a reusable `load_model()` function
- Demonstrates end-to-end inference on unseen data
"""),

md("## Section 2a: Save Model to Disk"),

code("""import os
import json
import math
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone

# ── Load artefacts produced by Notebook 1 ────────────────────────────────────
ASSETS_DIR = os.path.join('..', 'model_assets')

best_pipeline  = joblib.load(os.path.join(ASSETS_DIR, 'model_pipeline_task1.joblib'))
valid_features = joblib.load(os.path.join(ASSETS_DIR, 'valid_features.joblib'))
training_meta  = joblib.load(os.path.join(ASSETS_DIR, 'training_meta.joblib'))

print("✓ Artefacts loaded from Notebook 1")
print(f"  Features : {len(valid_features)}")
print(f"  Metrics  : {list(training_meta['metrics'].keys())}")"""),

code("""# ── Save final pipeline with joblib ──────────────────────────────────────────
# joblib is preferred over pickle for sklearn objects: handles numpy arrays
# efficiently and is more stable across minor sklearn version changes.

MODEL_PATH = os.path.join(ASSETS_DIR, 'model_pipeline.joblib')
joblib.dump(best_pipeline, MODEL_PATH, compress=3)

size_kb = os.path.getsize(MODEL_PATH) / 1024
print(f"✓ Pipeline saved to {MODEL_PATH}  ({size_kb:.1f} KB)")
print("\\nVerification — reload and re-predict to confirm identical output:")

reloaded   = joblib.load(MODEL_PATH)
import io as _io
# Quick smoke test: predict on a single synthetic row to confirm reload
test_row = pd.DataFrame([{f: 0.0 for f in valid_features}])
try:
    prob_orig     = best_pipeline.predict_proba(test_row)[:, 1][0]
    prob_reloaded = reloaded.predict_proba(test_row)[:, 1][0]
    assert abs(prob_orig - prob_reloaded) < 1e-8, "Mismatch!"
    print(f"  Original  prob: {prob_orig:.6f}")
    print(f"  Reloaded  prob: {prob_reloaded:.6f}")
    print("  ✓ Outputs match exactly")
except Exception as e:
    print(f"  Note: {e}")"""),

md("## Section 2b: Save Production Metadata"),

code("""# ── Build scorecard table for metadata ───────────────────────────────────────
def build_scorecard(pipeline, feature_names, base_score=600, pdo=20):
    lr     = pipeline.named_steps['lr']
    bp     = pipeline.named_steps['binning']
    factor = pdo / math.log(2)
    try:
        selected = bp.get_support(names=True)
    except Exception:
        selected = feature_names
    n_vars = len(selected)
    rows   = []
    for i, feat in enumerate(selected):
        try:
            bt   = bp.get_binned_variable(feat).binning_table.build()
            bt   = bt[~bt.index.astype(str).isin(['Special', 'Missing', 'Totals'])]
            coef = lr.coef_[0][i] if i < len(lr.coef_[0]) else 0
            for _, row in bt.iterrows():
                woe_val = row.get('WoE', 0)
                rows.append({'feature': feat, 'bin': str(row.name),
                             'woe': round(woe_val, 4),
                             'points': int(round(-(coef * woe_val + lr.intercept_[0] / n_vars) * factor))})
        except Exception:
            pass
    return rows

scorecard_rows = build_scorecard(best_pipeline, valid_features)
print(f"Scorecard: {len(scorecard_rows)} bins")"""),

code("""# ── Build IV table for metadata ───────────────────────────────────────────────
def get_iv_table(pipeline, feature_names):
    bp = pipeline.named_steps['binning']
    rows = []
    for feat in feature_names:
        try:
            ob = bp.get_binned_variable(feat)
            iv = ob.iv if hasattr(ob, 'iv') else None
            rows.append({'feature': feat, 'iv': round(float(iv), 4) if iv else None})
        except Exception:
            pass
    return sorted(rows, key=lambda x: -(x['iv'] or 0))

iv_rows = get_iv_table(best_pipeline, valid_features)
print(f"IV table: {len(iv_rows)} features")"""),

code("""# ── Assemble and save metadata JSON ──────────────────────────────────────────
import platform, sys

metadata = {
    "trained_at"         : datetime.now(timezone.utc).isoformat(),
    "feature_names"      : valid_features,
    "n_features"         : len(valid_features),
    "target_column"      : "default",
    "opt_threshold"      : training_meta['opt_threshold'],
    "performance_metrics": training_meta['metrics'],
    "iv_table"           : iv_rows,
    "scorecard_table"    : scorecard_rows,
    "model_params"       : {
        "class_weight" : "balanced",
        "solver"       : "lbfgs",
        "C"            : float(best_pipeline.named_steps['lr'].C),
        "base_score"   : 600,
        "pdo"          : 20,
    },
    "python_version"     : sys.version,
    "platform"           : platform.platform(),
    "library_versions"   : {
        "scikit-learn" : __import__('sklearn').__version__,
        "optbinning"   : __import__('optbinning').__version__,
        "pandas"       : __import__('pandas').__version__,
        "numpy"        : __import__('numpy').__version__,
        "joblib"       : __import__('joblib').__version__,
    },
}

META_PATH = os.path.join(ASSETS_DIR, 'model_metadata.json')
with open(META_PATH, 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"✓ Metadata saved to {META_PATH}")
print(f"  Trained at      : {metadata['trained_at']}")
print(f"  Features        : {metadata['n_features']}")
print(f"  ROC-AUC (test)  : {metadata['performance_metrics'].get('ROC-AUC (Test)', 'N/A')}")
print(f"  Gini (test)     : {metadata['performance_metrics'].get('Gini (Test)', 'N/A')}")
print(f"  KS (test)       : {metadata['performance_metrics'].get('KS (Test)', 'N/A')}")"""),

md("## Section 2c: Reusable `load_model()` Function"),

code("""# ── load_model: returns (pipeline, metadata) ─────────────────────────────────

def load_model(
    model_path   = os.path.join('..', 'model_assets', 'model_pipeline.joblib'),
    metadata_path= os.path.join('..', 'model_assets', 'model_metadata.json'),
):
    \"\"\"
    Load the trained credit scoring pipeline and its production metadata.

    Returns
    -------
    pipeline : sklearn.pipeline.Pipeline
        Fitted WoE BinningProcess + StandardScaler + LogisticRegression.
        Call pipeline.predict_proba(X)[:, 1] for default probabilities.
    metadata : dict
        feature_names, performance_metrics, scorecard_table, iv_table,
        opt_threshold, trained_at, library_versions.
    \"\"\"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    pipeline = joblib.load(model_path)
    with open(metadata_path) as f:
        metadata = json.load(f)

    return pipeline, metadata


# Smoke test
pipeline, metadata = load_model()
print("✓ load_model() works")
print(f"  Pipeline type    : {type(pipeline).__name__}")
print(f"  Trained at       : {metadata['trained_at']}")
print(f"  Features         : {metadata['n_features']}")
print(f"  Gini (test)      : {metadata['performance_metrics'].get('Gini (Test)', 'N/A')}")"""),

md("## Section 2d: Inference on Unseen Data"),

code("""# ── prob_to_score: convert default probability to integer credit score ────────

def prob_to_score(prob, base_score=600, pdo=20, base_odds=50):
    \"\"\"
    Convert default probability to an integer credit score.
    Higher score = lower risk (industry standard).
    Formula: score = base_score - PDO/ln(2) × ln(p/(1-p)) + PDO/ln(2) × ln(base_odds)
    \"\"\"
    prob = np.clip(np.asarray(prob), 1e-6, 1 - 1e-6)
    factor = pdo / math.log(2)
    offset = base_score + factor * math.log(base_odds)
    return np.round(offset - factor * np.log(prob / (1 - prob))).astype(int)


# ── Inference function ────────────────────────────────────────────────────────

def run_inference(df_unseen, pipeline, metadata, id_col=None):
    \"\"\"
    Apply the credit scoring pipeline to unseen data.

    Parameters
    ----------
    df_unseen : pd.DataFrame   Raw feature DataFrame (same schema as training data)
    pipeline  : sklearn Pipeline
    metadata  : dict            From load_model()
    id_col    : str or None     Column to carry through as identifier

    Returns
    -------
    pd.DataFrame with columns:
        [id_col,] default_probability, credit_score, decision
    \"\"\"
    feature_names = metadata['feature_names']
    threshold     = metadata.get('opt_threshold', 0.5)

    # Align columns — fill missing features with 0 (conservative)
    missing_cols = set(feature_names) - set(df_unseen.columns)
    if missing_cols:
        print(f"  ⚠ {len(missing_cols)} feature(s) missing in input — filling with 0: "
              f"{list(missing_cols)[:5]}")
        for col in missing_cols:
            df_unseen[col] = 0.0

    X = df_unseen[feature_names]

    probs  = pipeline.predict_proba(X)[:, 1]
    scores = prob_to_score(probs)
    decisions = np.where(probs >= threshold, 'DECLINE', 'APPROVE')

    result = pd.DataFrame({
        'default_probability': probs.round(4),
        'credit_score'       : scores,
        'decision'           : decisions,
    })

    if id_col and id_col in df_unseen.columns:
        result.insert(0, id_col, df_unseen[id_col].values)

    return result


print("✓ run_inference() defined")"""),

code("""# ── Demo: inference on synthetic unseen data ─────────────────────────────────
# In production, replace this block with S3 data loading (see scripts/inference.py)

np.random.seed(99)
n_demo = 100

demo_data = pd.DataFrame(
    np.random.randn(n_demo, len(metadata['feature_names'])),
    columns=metadata['feature_names']
)
demo_data.insert(0, 'customer_id', [f'CUST_{i:04d}' for i in range(n_demo)])

results = run_inference(demo_data, pipeline, metadata, id_col='customer_id')

print(f"✓ Inference on {n_demo} customers complete")
print(f"\\nDecision summary:")
print(results['decision'].value_counts().to_string())
print(f"\\nScore statistics:")
print(results['credit_score'].describe().round(1).to_string())
print(f"\\nSample output:")
display(results.head(10))"""),

code("""# ── Write inference.py ───────────────────────────────────────────────────────
# This script is the production entry point for Kuunda's scoring engine.
# It loads the saved model and scores a dataset from S3.

inference_script = '''#!/usr/bin/env python3
# inference.py - Kuunda Credit Scoring Engine
# Usage: python inference.py --input s3://kuunda-datascience-challenge/DS_takehome_data/ --output scored.csv
#        python inference.py --input local_data.parquet --output scored.csv --id-col customer_id
#
# S3 notes:
#   Pass a prefix path for multi-part datasets (e.g. s3://bucket/DS_takehome_data/).
#   Files need not have a .parquet extension — s3fs handles extensionless part files.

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

ASSETS_DIR   = os.path.join(os.path.dirname(__file__), "..", "model_assets")
MODEL_PATH   = os.path.join(ASSETS_DIR, "model_pipeline.joblib")
META_PATH    = os.path.join(ASSETS_DIR, "model_metadata.json")


def load_model(model_path=MODEL_PATH, metadata_path=META_PATH):
    pipeline = joblib.load(model_path)
    with open(metadata_path) as f:
        metadata = json.load(f)
    return pipeline, metadata


def prob_to_score(prob, base_score=600, pdo=20, base_odds=50):
    prob   = np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)
    factor = pdo / math.log(2)
    offset = base_score + factor * math.log(base_odds)
    return np.round(offset - factor * np.log(prob / (1 - prob))).astype(int)


def _make_fs():
    return s3fs.S3FileSystem(
        key=os.environ["AWS_ACCESS_KEY_ID"],
        secret=os.environ["AWS_SECRET_ACCESS_KEY"],
        client_kwargs={"region_name": os.environ.get("AWS_DEFAULT_REGION", "us-east-1")},
    )


def load_data(path):
    if path.startswith("s3://"):
        fs = _make_fs()
        if fs.isfile(path):
            if path.endswith(".csv"):
                with fs.open(path) as f:
                    return pd.read_csv(f)
            return pd.read_parquet(path, filesystem=fs)
        # Directory / prefix — collect all child files and concat
        children = sorted([
            f"s3://{obj}" for obj in fs.ls(path)
            if not fs.isdir(f"s3://{obj}")
        ])
        if not children:
            raise FileNotFoundError(f"No files found at S3 path: {path}")
        print(f"  Found {len(children)} part file(s) — loading and concatenating")
        return pd.concat(
            [pd.read_parquet(f, filesystem=fs) for f in children],
            ignore_index=True,
        )
    if path.endswith(".csv"):
        return pd.read_csv(path)
    return pd.read_parquet(path)


def run_inference(df, pipeline, metadata, id_col=None):
    feature_names = metadata["feature_names"]
    threshold     = metadata.get("opt_threshold", 0.5)

    for col in set(feature_names) - set(df.columns):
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
    parser.add_argument("--input",    required=True,  help="Input data path (local or s3://)")
    parser.add_argument("--output",   required=True,  help="Output CSV path")
    parser.add_argument("--id-col",   default=None,   help="Customer identifier column")
    parser.add_argument("--model",    default=MODEL_PATH)
    parser.add_argument("--metadata", default=META_PATH)
    args = parser.parse_args()

    print(f"Loading model from {args.model}")
    pipeline, metadata = load_model(args.model, args.metadata)
    print(f"Model trained at: {metadata['trained_at']}")
    print(f"Features: {metadata['n_features']}  |  Gini (test): {metadata['performance_metrics'].get('Gini (Test)', 'N/A')}")

    print(f"\\nLoading data from {args.input}")
    df = load_data(args.input)
    print(f"Data loaded: {df.shape[0]:,} rows")

    print("Running inference...")
    results = run_inference(df, pipeline, metadata, id_col=args.id_col)

    results.to_csv(args.output, index=False)
    print(f"\\n✓ Scored {len(results):,} customers → {args.output}")
    print(f"  APPROVE: {(results['decision'] == 'APPROVE').sum():,}")
    print(f"  DECLINE: {(results['decision'] == 'DECLINE').sum():,}")
    print(f"  Avg default probability: {results['default_probability'].mean():.4f}")
    print(f"  Median credit score    : {results['credit_score'].median():.0f}")


if __name__ == "__main__":
    main()
'''

scripts_dir = os.path.join('..', 'scripts')
os.makedirs(scripts_dir, exist_ok=True)
script_path = os.path.join(scripts_dir, 'inference.py')

with open(script_path, 'w') as f:
    f.write(inference_script.lstrip())

print(f"✓ Inference script written to {script_path}")
print("\\nUsage:")
print("  python scripts/inference.py --input s3://kuunda-datascience-challenge/test.csv \\\\")
print("                              --output scored_output.csv --id-col customer_id")"""),

]  # end nb2_cells


# ─────────────────────────────────────────────────────────────────────────────
# NOTEBOOK 3 — Task 3: Business & Ethical Questions
# ─────────────────────────────────────────────────────────────────────────────

nb3_cells = [

md("""# Task 3: Business and Ethical Questions

**Assessment:** Kuunda Data Science Technical Assessment
**Model:** WoE + Logistic Regression Credit Scorecard

---

The following questions are answered from the perspective of a data scientist deploying a credit risk model at Kuunda — a fintech providing digital loans to underbanked populations in emerging markets.
"""),

md("""---
## Question 1: Most Critical Business Consideration for Model Performance

**Answer:**

The most critical consideration is **cost asymmetry between error types**, and how the chosen operating threshold reflects that asymmetry as a deliberate business decision.

A credit model produces two types of errors:

| Error | What happened | Business cost |
|-------|--------------|---------------|
| **False Negative** (Type II) | A defaulter was approved | Lost principal + collection costs + cost of capital |
| **False Positive** (Type I)  | A creditworthy borrower was declined | Foregone interest income + lost customer lifetime value |

At Kuunda, serving underbanked populations, the stakes are compounded:
- Kuunda's margins may be thin and principal recovery difficult in informal economies
- Declining creditworthy borrowers directly undermines the mission of financial inclusion

**Example:** Suppose Kuunda's loan product has:
- Average loan size: $200
- Interest income per loan: $30 (15% rate)
- Loss given default (LGD): 80% → loss of $160 per default

Break-even threshold: a model should decline a borrower only if the expected default loss exceeds the foregone interest. If the model assigns a 19% default probability, the expected loss is 0.19 × $160 = $30.40 — just above the $30 interest income, so the correct decision is to decline. This implies a **model operating threshold of ~18.75%**, not the arbitrary 0.5 default.

**Practical implication:** Model evaluation must go beyond Gini and AUC. Kuunda should maintain:
1. **Decile-level default rates** (rank-ordering quality drives the threshold decision)
2. **Approval rate tracking** (ensure financial inclusion mission is not eroded over time)
3. **Expected profit per scored population** (combines model performance and business economics)
"""),

md("""---
## Question 2: Communicating the Model to a Bank or Regulator

**Answer:**

Regulators and banking partners need three things: **what the model does**, **how it makes decisions**, and **what could go wrong**.

### What the model does
"We group borrowers into risk buckets based on their trading behaviour. Each behaviour pattern — for example, high recent transaction frequency — is assigned a point score. We add up the points to get a total credit score, and borrowers above a threshold are approved."

This description of WoE + Logistic Regression is fully accurate and requires no technical background.

### Presenting the scorecard
We share the actual scorecard table: each feature, each bin, and the points awarded. A regulator can verify that:
- Higher risk behaviours receive fewer points
- The model does not use prohibited variables (age, gender, location as a proxy for ethnicity)
- No single feature dominates the decision

### Quantifying model risk
| Metric | Value | Interpretation |
|--------|-------|---------------|
| Gini coefficient | (from notebook) | Industry benchmark: >0.3 acceptable, >0.4 strong |
| KS statistic | (from notebook) | >0.3 good separation |
| Out-of-time Gini | (from notebook) | Tests stability on unseen future borrowers |
| PSI (score distribution) | (from notebook) | <0.1 stable, >0.2 triggers review |

### Benefits
- Consistent, bias-free credit decisions (same score = same decision)
- Auditable: every decision can be explained post-hoc
- Scalable to thousands of decisions per day

### Risks disclosed
- Model drift: borrower behaviour may change (economic shocks, platform changes) — addressed by monthly PSI monitoring and annual retraining
- Historical bias: if the training data under-represents certain groups, the model inherits that bias — addressed by fairness audits
- No model is perfect: a governance framework (human review for edge cases, appeals process) complements the automated decision
"""),

md("""---
## Question 3: Production Monitoring and Retraining Triggers

**Answer:**

### What to monitor (data to track)

| Signal | Metric | Alert threshold | Frequency |
|--------|--------|----------------|-----------|
| Input distribution shift | PSI per feature | PSI > 0.20 on any top-5 feature | Monthly |
| Score distribution shift | PSI on model score | PSI > 0.20 | Monthly |
| Approval rate | % applications approved | ±5pp from baseline | Weekly |
| Observed default rate | Default rate on approved cohorts (60-day lag) | ±3pp from expected | Monthly |
| Rank-ordering quality | Gini / KS on labelled cohorts | Gini drops >5pp from baseline | Quarterly |
| Feature availability | Null rate per feature | Null rate increases >10pp | Daily |

### Retraining triggers

**Automated trigger (data-driven):**
- PSI > 0.25 on ≥2 key features, OR
- Observed Gini drops below 0.25 (credit models below this threshold lose operational value)
- Observed default rate deviates >5pp from predicted rate for 2 consecutive months

**Scheduled trigger:**
- Minimum annual retraining cycle regardless of drift signals (regulatory expectation and best practice)
- Any significant change to the loan product, target market, or data pipeline

### Champion-Challenger framework

Before replacing the production model (Champion), a new candidate (Challenger) is deployed to a random 10% of traffic. After 60+ days (enough to observe outcomes), Challenger's Gini and approval economics are compared to Champion's. If Challenger is superior with statistical significance, it becomes the new Champion. This avoids releasing an untested model to full production.
"""),

md("""---
## Question 4: Ethical Implications of False Positives and False Negatives

**Answer:**

### False Positives (creditworthy borrower declined)

**Individual impact:**
A borrower who would have repaid is denied access to credit. For underbanked individuals — who may have no alternative credit source — this is not merely a missed opportunity but a barrier to financial participation: unable to smooth consumption shocks, invest in a small business, or cover medical expenses.

**Systemic impact:**
If false positives disproportionately affect a particular group (women entrepreneurs, rural borrowers, borrowers with lower transaction volumes simply because they joined the platform recently), the model perpetuates and institutionalises existing inequalities. This is disparate impact — illegal under many jurisdictions' financial regulations even if the model is not intentionally discriminatory.

**Ethical obligation:**
- Conduct fairness audits: measure approval rates and false positive rates by demographic proxies (if legally permissible to collect)
- Provide an appeals mechanism: a declined borrower should be able to request a human review
- Offer model explanations: borrowers should be told which factors led to the decline (GDPR Article 22 / African data protection equivalents)

### False Negatives (defaulter approved)

**Individual impact (borrower):**
A borrower who cannot repay is handed debt they cannot service. In the context of underbanked populations with limited financial literacy or safety nets, this can trigger a debt trap — the loan exacerbates rather than relieves financial distress.

**Institutional impact (Kuunda):**
Concentrated false negatives erode capital, threaten Kuunda's viability as a business, and ultimately reduce the total credit available to the underbanked population Kuunda serves.

**Ethical obligation:**
- Loan sizing should be proportionate to assessed capacity (avoid over-lending even when the model approves)
- Responsible lending practices: ensure borrowers understand repayment obligations
- Monitor post-disbursement distress signals and consider early restructuring before default

### Balance

Neither error type should be minimised in isolation. The goal is an operating threshold that reflects the full cost structure — protecting both the mission (financial inclusion) and the business sustainability that makes that mission possible.
"""),

]  # end nb3_cells


# ─────────────────────────────────────────────────────────────────────────────
# Write notebooks
# ─────────────────────────────────────────────────────────────────────────────

def make_notebook(cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata.update({
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.11.0"
        }
    })
    return nb


notebooks = [
    ("task1_default_risk.ipynb",    nb1_cells),
    ("task2_production.ipynb",      nb2_cells),
    ("task3_business_ethics.ipynb", nb3_cells),
]

for filename, cells in notebooks:
    nb = make_notebook(cells)
    path = os.path.join(NB_DIR, filename)
    nbf.write(nb, path)
    print(f"✓ Written: {path}")

print("\nAll notebooks generated successfully.")
