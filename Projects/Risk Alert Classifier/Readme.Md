# 🚨 Risk Alert Classifier

An early-warning system for a digital banking platform that flags customers likely to default on payments or engage in fraudulent behaviour. The project compares several classification models on an imbalanced dataset, handles the class imbalance, tunes hyperparameters, and serves the final model through a Streamlit app.

**Live app:** `<add your Streamlit URL here>`
**Video explanation:** `<add your Google Drive or YouTube unlisted link here>`

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Results](#results)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Streamlit App](#streamlit-app)
- [Limitations](#limitations)
- [Technologies Used](#technologies-used)

---

## Problem Statement

The bank wants an early-warning system that identifies high-risk customers before they default or commit fraud. Risky customers are a small minority, so a model can look accurate while missing most of them. The main goal is therefore to **minimise false negatives**: missing a risky customer costs the bank more than a false alarm.

---

## Dataset

**File:** `Risk_Alert_Classifier_Dataset_4600.csv`

| Item | Detail |
|---|---|
| Customers | 4,600 (no duplicate IDs) |
| Target | `risk_status`: `0` = Low Risk, `1` = High Risk |
| High-risk share | About 12% (557 of 4,600) |
| Missing values | Seven columns, each under 5% missing |

**Feature groups:**

- **Demographic:** `age`, `gender`, `region`, `employment_type`
- **Financial:** `annual_income_inr`, `debt_balance_inr`, `monthly_spend_inr`
- **Credit behaviour:** `credit_score`, `credit_utilization_ratio`, `missed_payments_12m`, `avg_late_payment_days`, `cash_advance_count_6m`
- **Activity:** `monthly_transaction_count`, `complaints_last_6m`, `failed_login_attempts_3m`, `account_tenure_months`

Dropped columns: `customer_id` (an identifier) and `last_transaction_date` (a raw date, not used for this version).

---

## Project Workflow

1. **Data preparation**
   - Drop the ID and date columns.
   - Fill blank text values with `"Unknown"` and one-hot encode the text columns.
   - Split 80/20 with `stratify=y`, so both sets keep the same high-risk share.
   - Fill missing numbers with **KNN Imputer** (5 neighbours) inside each Pipeline, so the imputer learns from training data only.

2. **Baseline:** Logistic Regression with scaling.

3. **Handling imbalance:** Under-sampling, over-sampling, SMOTE and ADASYN, applied inside an imbalanced-learn Pipeline so only the training data is resampled.

4. **Tree-based models:** Decision Tree and Random Forest, with train and test accuracy compared to check overfitting.

5. **Tuning:** Randomized Search CV for both tree models, then Grid Search CV on the best Random Forest. Scoring uses F1.

6. **Evaluation:** Confusion matrix, precision, recall, F1, AUC-ROC and ROC curves on the untouched test set.

7. **Deployment:** A Streamlit app that loads the tuned Random Forest and scores new customers.

---

## Results

All figures below are from the test set (920 customers, 20% of the data).

**Final model: tuned Random Forest** (`max_depth=15`, `min_samples_leaf=2`, `n_estimators=100`)

| Metric | Value |
|---|---|
| Recall (high risk) | 0.982 |
| Precision (high risk) | 0.991 |
| F1-Score | 0.986 |
| False negatives (missed risky customers) | 2 |
| False positives (safe customers flagged) | 1 |

**Confusion matrix (final model)**

|  | Predicted Low Risk | Predicted High Risk |
|---|---|---|
| **Actual Low Risk** | 808 | 1 (Type-I) |
| **Actual High Risk** | 2 (Type-II) | 109 |

**Why the final model was chosen:** the Random Forest had the best balance of recall and precision, and it had the smallest gap between training and test accuracy among the tree models. A single Decision Tree reached 1.00 training accuracy but 0.973 test accuracy, which is a sign of overfitting.

**Why accuracy alone is not enough:** always predicting "low risk" would score 0.879 accuracy on this test set and catch no risky customers.

> ⚠️ **Read the Limitations section before quoting these numbers.** Several models score near-perfectly on this dataset.

---

## Project Structure

```
Risk-Alert-Classifier/
│
├── Risk_Alert_Classifier_Dataset_4600.csv   # Dataset
├── Risk_Alert_Classifier.ipynb              # Full analysis notebook (Parts A–H)
├── app.py                                   # Streamlit application
├── README.md                                # Project documentation
├── requirements.txt                         # Python dependencies
└── screenshots/                             # App and notebook screenshots
```

---

## Installation

**Requirements:** Python 3.9 or newer.

1. Clone the repository:

```bash
git clone <your-repo-url>
cd Risk-Alert-Classifier
```

2. Create and activate a virtual environment:

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

3. Install the dependencies:

```bash
pip install -r requirements.txt
```

If you don't have a `requirements.txt` yet, install the packages directly:

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib streamlit jupyter
```

---

## How to Run

**Notebook:** open `Risk_Alert_Classifier.ipynb` in Jupyter or VS Code, select the `.venv` kernel, and run **Restart & Run All**.

```bash
jupyter notebook Risk_Alert_Classifier.ipynb
```

**Streamlit app:**

```bash
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

---

## Streamlit App

The app has three tabs:

- **Check a Customer:** enter a customer's details, see the risk probability, and get a Low or High Risk result. A sidebar slider sets the decision threshold.
- **Model Performance:** accuracy, precision, recall, F1 and AUC-ROC on the test set, with the confusion matrix and ROC curve.
- **Data Explorer:** dataset summary, high-risk share by region, and a data preview.

**Threshold:** the default is 0.30, not 0.50. A lower threshold catches more risky customers at the cost of more false alarms, which suits this project's goal of minimising missed risks.

---

## Limitations

- **Near-perfect scores.** Most models in the notebook score close to 1.0 on the test set. Real credit data rarely separates this cleanly, so the dataset may be synthetic or the label may be derived from these features. Confirm the dataset's origin before relying on these results in production.
- **Single split.** Results come from one 80/20 split (`random_state=42`). Cross-validation results are not reported in this README.
- **Simple missing-value handling.** KNN Imputer fills blanks from similar customers, and a blank text value becomes its own `"Unknown"` category. Missingness is not flagged as a separate feature in the model.
- **No time-based validation.** `last_transaction_date` is dropped, so the model does not use recency.
- **Threshold choice.** The 0.30 threshold was chosen for this project's goal, not calibrated against real business costs.

---

## Technologies Used

- **Python** with **pandas** and **NumPy** for data handling
- **scikit-learn** for models, pipelines, imputation, tuning and metrics
- **imbalanced-learn** for under-sampling, over-sampling, SMOTE and ADASYN
- **matplotlib** for plots
- **Streamlit** for the web app
- **Jupyter Notebook** for the analysis

---

## Author

**Bhatti Pushkar**
