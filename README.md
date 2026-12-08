# Churn Analysis — Customer Churn Analysis and Prediction

This project analyzes customer churn using customer-level telecommunications data. It includes exploratory analysis, customer segmentation, statistical testing, four machine-learning models, and an interactive Streamlit interface.

## Data privacy and availability

The dataset used for this project comes from a confidential internship context. It is **not published in this repository** and must not be redistributed. Customer-level records, screenshots containing customer information, and derived outputs that could disclose confidential information are intentionally excluded.

The project code expects an authorized, locally available file named `data.csv`. You must have permission to use the data before running the analysis. The dataset is read with a semicolon (`;`) delimiter and `latin5` encoding. To use a different path, set the `CHURN_DATA_PATH` environment variable.

Because the source data is confidential and is not included, the reported model metrics are not published here and the full analysis cannot be reproduced from this repository alone. No performance figures are estimated or fabricated.

## Repository structure

The current tracked repository contains:

```
├── .github/
│   └── workflows/
│       └── churn-validation.yml
├── README.md
├── churn_analysis.py
├── download
└── requirements.txt
```

The application creates a `fig/` directory at runtime when visualizations are generated. The confidential `data.csv` file is supplied locally and is not committed to GitHub.

## Project workflow

### 1. Data preparation
- Normalize column names and create age-group and subscription-tenure features.
- Convert `SUBSCRIPTION_MONTHS` to years by dividing by 12.
- Validate required columns and the binary churn target.

### 2. Exploratory analysis and segmentation
- Analyze churn rates by subscription tenure, city, package, age group, gender, and reason code.
- Examine early churn among customers with less than one year of tenure.
- Generate segment visualizations and cross-segment heatmaps through Streamlit.

### 3. Statistical analysis
- **Subscription tenure:** Mann–Whitney U test and rank-biserial correlation.
- **Age:** Welch's t-test and Hedges' g effect size.
- **Categorical variables:** Chi-square test and Cramér's V.
- `REASON_CODE` is used for descriptive analysis only because it may become available after churn; it is excluded from model features.

### 4. Machine-learning models
Four classifiers are trained and compared:
- Logistic Regression with scaled features and balanced class weights
- Decision Tree with a maximum depth of 5
- Random Forest with a maximum depth of 10 and balanced subsampling
- XGBoost with class weighting through `scale_pos_weight`

The script calculates Accuracy, Precision, Recall, F1-score, and ROC-AUC, and generates confusion matrices and ROC/precision-recall curves. Metrics are printed when the analysis is run with authorized data; they are not included in this public README because the underlying internship dataset is confidential.

### 5. Prediction interface
The Streamlit form accepts information about a new customer and returns churn probabilities from the four trained models.

## Modeling and leakage controls

The code performs the train/test split before learning numeric imputation medians, categorical levels, or the feature scaler. Those transformations are learned from the training partition and then applied to the test partition. `REASON_CODE` is excluded from prediction features to avoid using a field that may only be known after churn.

The current implementation uses a single stratified 80/20 holdout split. It does not claim cross-validation or report independently reproducible performance without access to the authorized source data.

## Installation and usage

```bash
git clone https://github.com/ibrahimSalihreisoglu/Churn-Analysis.git
cd Churn-Analysis
pip install -r requirements.txt
```

Place your authorized `data.csv` file in the project root, then run:

```bash
streamlit run churn_analysis.py
```

Alternatively, set `CHURN_DATA_PATH` to the location of the authorized dataset before launching the app.

## Technologies

- Python, Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn, XGBoost
- SciPy
- Streamlit

## Note on reproducibility

This repository publishes the analysis code and application structure, not the confidential internship dataset. Anyone running the project must supply their own authorized input file with the expected schema. Results will depend on that input data and should not be compared with unpublished internship results.

## Medium

[Read my Medium article](https://medium.com/@ibrahim.salihreisoglu/gizlilik-notu-fce4f03bb6d3)
