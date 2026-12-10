# Credit Card Fraud Detection: Supervised Learning

Imbalanced classification of credit card transactions, with the decision threshold tuned for business value rather than the default 0.5 cutoff.

## Project Overview

Digital payment platforms process millions of transactions a day, and only a small fraction are fraudulent. Missing fraud costs money and damages customer trust, while flagging legitimate transactions costs analyst time and annoys customers. This project:

- Handles extreme class imbalance with undersampling, SMOTE and class weighting.
- Compares Logistic Regression, Random Forest and XGBoost using Precision, Recall, F1 and PR-AUC.
- Tunes the XGBoost model and selects decision thresholds from the precision-recall curve.
- Runs a cost-benefit analysis in INR to choose the threshold.

## Dataset

- Source: [Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Full dataset: 284,807 transactions, 30 features (V1 to V28 are PCA-transformed, plus `Time` and `Amount`), target `Class` (1 = fraud, 0 = legitimate).
- Used in this project: a 50,000-row sample that keeps all fraud rows. Fraud is about 1% of the sample.

## Optimal Threshold

- **Chosen threshold (F1-optimal, XGBoost tuned): `0.6871`**
- Stored on the saved pipeline as `optimal_threshold_`.
- Business alternative (Recall >= 0.90): `0.0072`

## Results

| Model | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) | PR-AUC | Threshold |
|---|---|---|---|---|---|
| Logistic Regression | 0.8190 | 0.8776 | 0.8473 | 0.8856 | 0.5000 |
| Random Forest | 0.9348 | 0.8776 | 0.9053 | 0.9061 | 0.5000 |
| XGBoost Baseline | 0.9053 | 0.8776 | 0.8912 | 0.9055 | 0.5000 |
| XGBoost Tuned | 0.9551 | 0.8673 | 0.9091 | 0.9060 | 0.5000 |
| XGBoost Tuned (F1-optimal) | 0.9551 | 0.8673 | 0.9091 | 0.9060 | 0.6871 |
| XGBoost Tuned (Recall >= 0.90) | 0.4009 | 0.9082 | 0.5562 | 0.9060 | 0.0072 |

Net benefit per 50,000 transactions at threshold 0.1 (the highest of the thresholds tested): `₹1,898,250`

## Repository Contents

| File | Description |
|---|---|
| `FraudDetection_SupervisedLearning.ipynb` | Full notebook, executed end to end |
| `fraud_detection_model.pkl` | Saved sklearn Pipeline (scaler + tuned XGBoost) |
| `summary_report.md` | Business summary and recommendation |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |

## How to Run

1. Download `creditcard.csv` from the Kaggle link above and place it in the same folder as the notebook.
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open `FraudDetection_SupervisedLearning.ipynb` and run all cells from the top.
4. To use the saved model:
   ```python
   import joblib
   model = joblib.load("fraud_detection_model.pkl")
   proba = model.predict_proba(raw_transactions)[:, 1]
   label = (proba >= model.optimal_threshold_).astype(int)
   ```
   `raw_transactions` must have the same columns as the training features: `V1` to `V28`, `Amount_log`, `Hour`. The pipeline does the scaling itself.

