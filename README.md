# Credit Scoring Model

A binary classification machine learning project that predicts an individual's creditworthiness (likelihood of loan default) using historical financial and credit bureau data.

## Objective
Predict whether a borrower will repay a loan (`0`) or default (`1`) using supervised classification algorithms, engineered financial features, and imbalance-aware evaluation metrics.

## Dataset
- **Source:** [Credit Risk Dataset on Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)
- **Original Size:** 32,581 rows × 12 columns
- **Cleaned Size:** 32,409 rows (removed 165 exact duplicates, 5 rows with `person_age > 100`, and 2 rows with `person_emp_length > 60`)
- **Class Distribution:** 78.1% Non-Default (`0`) vs. 21.9% Default (`1`)

## Workflow & Feature Engineering
1. **Data Cleaning & EDA:** Identified class imbalance, extreme outliers, and key risk drivers (`loan_grade`, `person_home_ownership`, `loan_percent_income`, and `loan_int_rate`).
2. **Feature Engineering:** Created four financial risk features:
   - `income_to_loan_ratio` (`person_income / loan_amnt`) — ranked **#1 most important feature**
   - `credit_hist_to_age_ratio` (`cb_person_cred_hist_length / person_age`)
   - `high_loan_burden` (flag for `loan_percent_income >= 0.30`; defaults jump from 15.2% to 65.6%)
   - `est_annual_interest` (`loan_amnt * loan_int_rate / 100`)
3. **Leakage-Free Preprocessing:** Performed a stratified 80/20 train-test split *before* imputing missing values (`person_emp_length` and `loan_int_rate` filled with training-set medians) and scaling numerical features with `StandardScaler`.

## Model Comparison (Test Set — 6,482 Borrowers)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.8064 | 0.5397 | **0.7807** | 0.6382 | 0.8756 |
| Decision Tree | 0.9178 | 0.8560 | 0.7504 | 0.7997 | 0.9152 |
| **Random Forest (Best)** | **0.9347** | **0.9663** | 0.7271 | **0.8298** | **0.9370** |

**Key Takeaway:** Random Forest achieved the highest overall **F1-Score (0.8298)** and **ROC-AUC (0.9370)**. When it flags a borrower as likely to default, it is correct **96.6%** of the time.

## Visual Results

### ROC Curve Comparison
![ROC Curve Comparison](figures/05_roc_curve_comparison.png)

### Confusion Matrix (Random Forest)
![Confusion Matrix](figures/04_confusion_matrix.png)

### Top 10 Most Important Features
![Feature Importance](figures/06_feature_importance.png)

## Project Structure

```text
credit-scoring-model/
├── data/
│   └── credit_risk_dataset.csv
├── figures/
│   ├── 01_target_distribution.png
│   ├── 02_default_by_grade.png
│   ├── 03_correlation_heatmap.png
│   ├── 04_confusion_matrix.png
│   ├── 05_roc_curve_comparison.png
│   └── 06_feature_importance.png
├── models/
│   └── credit_scoring_rf.joblib
├── notebooks/
│   └── credit_scoring_model.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```

## How to Run Locally

```bash
# 1. Clone the repository
git clone [https://github.com/umezurikeebubechi001-ctrl/credit-scoring-model.git](https://github.com/umezurikeebubechi001-ctrl/credit-scoring-model.git)
cd credit-scoring-model

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Open notebooks/credit_scoring_model.ipynb in VS Code or Jupyter
```