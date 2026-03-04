# CLAUDE.md — Churn-Analysis

AI assistant guide for the Churn-Analysis repository. Read this before making any changes.

---

## Project Overview

End-to-end customer churn analysis and prediction application built with Python and Streamlit. The entire workflow lives in a single script (`Projeapp.py`) that runs sequentially: data loading → EDA → segmentation → statistical tests → ML modeling → interactive prediction UI.

---

## Repository Structure

```
Churn-Analysis/
├── Projeapp.py       # Main application (659 lines, monolithic)
├── README.md         # Project overview and tech stack
├── CLAUDE.md         # This file
└── data.csv          # Input data (NOT tracked in git — must be provided locally)
```

**Runtime-generated output** (not tracked):
```
fig/                  # PDF chart exports (created automatically on first run)
```

---

## Running the Application

```bash
streamlit run Projeapp.py
```

The application requires `data.csv` in the working directory. There is no CLI entrypoint or test suite.

---

## Data File

| Property | Value |
|---|---|
| Filename | `data.csv` |
| Delimiter | `;` (semicolon) |
| Encoding | `latin5` |

**Required columns** (before normalization):

| Column | Type | Notes |
|---|---|---|
| `ID` | int | Row identifier |
| `AGE` | numeric | Customer age |
| `SUBSCRIPTION_MONTHS` | numeric | Renamed to `SUBSCRIPTION_YEARS` in code |
| `GENDER` | categorical | |
| `CITY` | categorical | |
| `PACKAGE` | categorical | |
| `REASON_CODE` | categorical | |
| `INVERTION_APPLIED` | categorical | |
| `CHURN` | binary (0/1) | Target variable |

Column names are normalized at load time: stripped, uppercased, spaces → underscores.

---

## Code Architecture — Module-by-Module

### Section 1 (lines 1–90): Imports + Data Loading + Cleaning
- Reads `data.csv` with semicolon delimiter and latin5 encoding
- Normalizes column names
- Renames `SUBSCRIPTION_MONTHS` → `SUBSCRIPTION_YEARS`
- Creates two engineered features:
  - `SUBS_GROUP`: bins `[0-1, 2-3, 4-5, 6+]` years (Turkish labels: "0-1 yıl" etc.)
  - `AGE_GROUP`: bins `[18-25, 26-35, 36-45, 46-60, 61+]`
- Prints basic diagnostics (head, describe, info, null counts)

### Section 2 (lines 91–192): Churn Segmentation
- Cohort-based analysis by `COHORT_GRUBU` (same bins as `SUBS_GROUP`)
- Summary tables for: CITY, PACKAGE, AGE_GROUP, GENDER, REASON_CODE
- Each summary has columns: `kisi_sayisi`, `churn_sayisi`, `ikna_sayisi`, `churn_orani_%`, `ikna_orani_%`
- Early churn analysis for customers with `SUBSCRIPTION_YEARS < 1`

### Section 3 (lines 174–192): Early Churn Breakdown
- Filters `CHURN==1` AND `SUBSCRIPTION_YEARS < 1`
- Prints top-6 distribution by: SUBS_GROUP, PACKAGE, CITY, AGE_GROUP, GENDER, REASON_CODE

### Section 4 (lines 193–290): Streamlit Visualization UI
- Two chart modes (radio button): "CHURN oranı" (bar chart) and "Isı haritası" (heatmap)
- Charts are saved as PDFs to `fig/` directory
- Uses `st.pyplot()` to render in browser

### Section 5 (lines 292–383): Statistical Tests
- **Mann–Whitney U test**: `SUBSCRIPTION_YEARS` vs `CHURN` (non-parametric, two-sided + directional)
- **Welch t-test + Hedges' g**: `AGE` vs `CHURN`
- **Chi-square + Cramér's V**: for `GENDER`, `PACKAGE`, `CITY_GROUPED`, `REASON_GROUPED`
  - Rare categories grouped as "Other" (threshold: `< 5` occurrences)
  - Effect sizes: `V < 0.1` → "küçük", `< 0.3` → "orta", `≥ 0.3` → "büyük"
  - Creates new columns `CITY_GROUPED` and `REASON_GROUPED` on `veri` dataframe

### Section 6 (lines 385–598): ML Modeling + Evaluation
Four classifiers trained on the same stratified 80/20 split (`random_state=42`):

| Model | Key config |
|---|---|
| Logistic Regression | `max_iter=5000`, `class_weight="balanced"`, **requires StandardScaler** |
| Decision Tree | `max_depth=5`, `class_weight="balanced"` |
| Random Forest | `max_depth=10`, `min_samples_split=10`, `min_samples_leaf=5`, `class_weight="balanced_subsample"` |
| XGBoost | `learning_rate=0.08`, `max_depth=5`, `subsample=0.9`, `colsample_bytree=0.9`, `scale_pos_weight=pos_ratio` |

**Feature matrix**:
- Numeric: `AGE`, `SUBSCRIPTION_YEARS`
- Categorical (one-hot, `drop_first=True`): `GENDER`, `PACKAGE`, `CITY_GROUPED`, `REASON_GROUPED`

**Important**: Logistic Regression uses `scaler.transform(x_train_raw)` / `scaler.transform(x_test_raw)`. The other three models use raw (unscaled) features. Keep this distinction when modifying the prediction form.

Outputs: feature importance plots, confusion matrices, ROC curves, Precision–Recall curves, comparison table.

### Section 7 (lines 600–659): Interactive Prediction Form (Streamlit)
- `st.form` with inputs: Age, Subscription years, Gender, City, Package, Reason
- Missing numerics imputed with training-set mean
- New customer encoded with `pd.get_dummies(drop_first=True)` then reindexed to match training columns (`x.columns`)
- All four models predict in parallel; results shown in `st.table`

---

## Key Conventions

### Naming
- **Variable names are Turkish**: `veri` (data), `kisi_sayisi` (person count), `churn_sayisi` (churn count), `ikna_sayisi` (retained count), `ikna_orani` (retention rate), `erken_CHURN` (early churn), `ozet_kayitlar` (summary records)
- **Column names are English** (uppercase after normalization)
- **UI labels are Turkish**: chart titles, axis labels, Streamlit text
- Python snake_case convention throughout

### Data Processing
- Always normalize column names (uppercase, underscore) before using them
- `CITY_GROUPED` and `REASON_GROUPED` are created in Section 5 — they must exist before Section 6 and 7 run
- The `veri` dataframe is mutated in-place across sections (columns are added progressively)
- Rare city/reason categories (`< 5` occurrences) are replaced with `"Other"`

### Machine Learning
- `random_state=42` everywhere for reproducibility
- Class imbalance handled via `class_weight="balanced"` (LR, DT), `class_weight="balanced_subsample"` (RF), `scale_pos_weight` (XGBoost)
- `drop_first=True` in `pd.get_dummies` — must be consistent between training and prediction
- Training features stored in `x` (DataFrame) — its `.columns` attribute is used to align prediction input

### Streamlit
- Script runs top-to-bottom: all ML models are trained before the prediction form is rendered
- No `st.cache_data` or session state — models retrain on every page reload
- Figures saved to `fig/` as PDFs at 300 DPI

---

## Dependencies

No `requirements.txt` exists. Install manually:

```bash
pip install pandas numpy matplotlib seaborn scipy statsmodels scikit-learn xgboost streamlit
```

Approximate versions tested (as of early 2026):
- Python 3.10+
- scikit-learn ≥ 1.3
- XGBoost ≥ 2.0
- Streamlit ≥ 1.30

---

## Known Limitations / Gaps

1. **No `requirements.txt`** — dependencies must be installed manually
2. **No `.gitignore`** — `data.csv` and `fig/` should be excluded
3. **No tests** — there is no test suite or test data
4. **No CI/CD** — no GitHub Actions or linting configuration
5. **Models retrain on every page load** — no model persistence (pickle/joblib)
6. **Hardcoded data path** — `"data.csv"` on line 49; no config file
7. **`multipletests` imported but unused** — line 21
8. **Mixed execution context** — `print()` statements run at app startup, not on user interaction
9. **`applymap` deprecation** — line 269 uses `.applymap()` which is deprecated in pandas ≥ 2.1; use `.map()` instead

---

## Common Tasks for AI Assistants

### Adding a new feature column
1. Add it to the `cat_cols` or `num_cols` lists in Section 6 (line 390–391)
2. Ensure it is included in `new_cust` DataFrame in Section 7 (line 631–638)
3. Add the corresponding `st.selectbox` or `st.text_input` in the prediction form (lines 607–613)

### Adding a new ML model
1. Train it after the existing four models (after line 441)
2. Add its predictions/probabilities to the comparison DataFrame `cmp` (lines 514–530)
3. Add a confusion matrix entry to `cms` list (line 535–540)
4. Add ROC curve + Precision–Recall curve plots
5. Add it to the prediction table in Section 7 (lines 654–659)

### Changing the data source path
- Edit line 49: `veri = pd.read_csv("data.csv", sep=';', encoding='latin5')`

### Fixing the `applymap` deprecation warning
- Line 269: replace `.applymap(...)` with `.map(...)`

### Adding model persistence
- After training, save with `joblib.dump(model, "model_name.joblib")`
- Load at app start with `joblib.load("model_name.joblib")` inside `@st.cache_resource`

---

## Git Workflow

- Main development branch: `master` / `main`
- Feature branches follow the pattern: `claude/<description>-<session-id>`
- Commit messages should be descriptive and in English
