# Churn Analysis — Customer Churn Analysis and Prediction

This project analyzes customer churn using telecommunications customer data. It covers data preparation, segmentation, statistical testing, and a comparison of four machine-learning models. A Streamlit interface provides interactive visualizations and a form for generating churn predictions.

## Repository Structure

```
├── churn_analysis.py       # Main script (EDA, modeling, and Streamlit UI)
├── data.csv                # Dataset (provided by the user; not included in this repository)
├── fig/                    # Saved figures
├── requirements.txt
├── .gitignore
└── README.md
```

## Project Workflow

### 1. Data Preparation
- Normalize column names and create age-group and subscription-tenure features.
- Convert `SUBSCRIPTION_MONTHS` to years by dividing it by 12.

### 2. Churn Segmentation
- Analyze churn rates by subscription tenure, city, package, age group, gender, and reason code.
- Examine early churn among customers with less than one year of tenure.

### 3. Visualization (Streamlit)
- Bar charts showing churn rates across selected segments.
- Heatmaps for cross-segment comparisons.

### 4. Statistical Tests
- **Subscription tenure:** Mann–Whitney U test and rank-biserial correlation.
- **Age:** Welch's t-test and Hedges' g effect size.
- **Categorical variables:** Chi-square test and Cramér's V.
- `REASON_CODE` is excluded from the prediction model because it may only become available after churn. It is used for descriptive analysis only.

### 5. Modeling
Four models are trained and compared:

| Model | Configuration |
|---|---|
| Logistic Regression | Scaled data, balanced class weights |
| Decision Tree | `max_depth=5`, balanced classes |
| Random Forest | `max_depth=10`, `balanced_subsample` |
| XGBoost | Class balancing with `scale_pos_weight` |

Evaluation metrics and plots include Accuracy, Precision, Recall, F1-score, ROC-AUC, the confusion matrix, and ROC and precision-recall curves.

### 6. Prediction Form
The Streamlit form accepts information about a new customer and returns churn probabilities from the four models. Categorical variables are encoded using information learned from the training data only, after the train/test split.

## Data Notes

The customer-level `data.csv` file is not included in this repository. Before running the application, place a dataset that you are authorized to use in the project root and name it `data.csv`.

The file is read using a semicolon (`;`) delimiter and `latin5` encoding. By default, the application looks for `data.csv` in the project root. To use a different location, set the `CHURN_DATA_PATH` environment variable.

The application cannot run without the data file. Because the dataset is not included in this repository, the model results cannot be reproduced automatically from the repository alone.

## Installation and Usage

```bash
git clone https://github.com/ibrahimSalihreisoglu/Churn-Analysis.git
cd Churn-Analysis
pip install -r requirements.txt
streamlit run churn_analysis.py
```

## Technologies

- Python, Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn, XGBoost
- SciPy (statistical tests)
- Streamlit (interactive application)

## Medium

[Read my Medium article](https://medium.com/@ibrahim.salihreisoglu/gizlilik-notu-fce4f03bb6d3)
