# Robust Regression Engine

Predicting house prices (INR) with regularized linear models, tree-based models, and Support Vector Regression, using cross-validation to tune and compare them.

## Project status

| Part | Tasks | Status |
|---|---|---|
| A. Theory | 1–5 | Done (markdown in notebook) |
| B. Data and preprocessing | 6–8 | Done; the scaling cell needs a fix (see Known issues) |
| C. Ridge and Lasso | 9–12 | Done |
| D. Cross-validation strategies | 13–14 | Done |
| E. Decision tree | 15–16 | Done |
| E. Random Forest | 17–18 | Not yet in the notebook |
| F. SVR | 19–21 | Done |
| G. Model comparison | 22–24 | Done |
| H. Report, Streamlit app, video | 25–26 | Not yet |

## Dataset

- **File:** `H_Prediction.csv`
- **Rows:** 3,800 (no missing values)
- **Target:** `house_price_inr` (range about ₹15 lakh to ₹5.9 crore)
- **Features (9):** `area_sqft`, `bedrooms`, `bathrooms`, `location_score`, `property_age`, `distance_city_km`, `near_school`, `near_metro`, `crime_rate_index`
- **Dropped:** `property_id` (identifier), `sale_date` (not used as a feature)
- **Split:** 80/20 train-test (3,040 / 760), `random_state=42`

Data observations from the notebook's `describe()` output:
- `area_sqft` has a minimum of exactly 500, which suggests values were clipped at a floor.
- `crime_rate_index` has a minimum of exactly 0.5, which suggests the same.
- `property_age` goes up to 80, which is an unusually high value. It was kept.

## Method

1. **Split** the data. The test set is used only for the final comparison.
2. **Scale inside pipelines** (`StandardScaler` + model), so each cross-validation fold scales on its own training data only.
3. **Tune** alpha (Ridge, Lasso), depth and leaf size (tree), and C, gamma, epsilon (SVR) with 5-fold `GridSearchCV` on the training set.
4. **Compare** models on the test set with MSE, MAE, RMSE, and R².
5. **Diagnose** overfitting and underfitting by comparing train and test error.

## Results

### Test set (tuned models)

| Model | RMSE (INR) | MAE (INR) | R² |
|---|---|---|---|
| SVR RBF | 2,250,456 | 1,645,393 | 0.937 |
| Lasso | 2,558,344 | 1,959,445 | 0.919 |
| Ridge | 2,558,783 | 1,958,960 | 0.919 |
| SVR linear | 2,578,720 | 1,951,290 | 0.917 |
| Decision tree (no depth limit) | 3,379,145 | 2,480,762 | 0.858 |

### Cross-validation strategies (Ridge, training data)

| Strategy | Folds | Mean RMSE (INR) | Std RMSE (INR) |
|---|---|---|---|
| K-Fold | 5 | 2,511,660 | 86,551 |
| Stratified K-Fold (price bins) | 5 | 2,508,718 | 78,063 |
| LOOCV | 3,040 | 1,918,209 | 1,618,297 |
| Time Series Split | 5 | 2,511,685 | 102,091 |

The LOOCV row is not directly comparable: each fold is a single row, so its standard deviation describes single-row errors rather than fold-level spread.

### Tree depth and leaf size

| max_depth | min_samples_leaf | Leaves | Train RMSE | Test RMSE | Test R² |
|---|---|---|---|---|---|
| 3 | 1 | 8 | 3,974,854 | 4,193,886 | 0.782 |
| 5 | 10 | 32 | 2,739,161 | 3,063,631 | 0.883 |
| 10 | 5 | 381 | 1,712,242 | 2,915,238 | 0.894 |
| None | 1 | 3,040 | 0 | 3,379,145 | 0.858 |

### Lasso and Ridge coefficients

At the tuned alpha, Lasso kept all 9 features (none were set to zero), so the two models produce nearly identical coefficients. The largest effects are `area_sqft` (about +6.9M per standard deviation), then `location_score` (about +3.7M). `property_age` and `crime_rate_index` have negative coefficients.

## Key findings

- **Best model on the test set:** SVR with an RBF kernel (tuned C=10, gamma=0.01, epsilon=0.1). It has the lowest RMSE and highest R².
- **Linear vs non-linear:** The RBF SVR beats the linear SVR (2.25M vs 2.58M RMSE), which suggests the relationships are not purely linear.
- **Regularization:** Ridge and Lasso differ very little on this data. Their train and test errors are nearly identical, so regularization is not the main issue here.
- **Overfitting:** The unlimited decision tree has zero training error and a test RMSE 50% higher than the other models. It memorizes the training data. Limiting depth to 10 and leaf size to 5 reduces test error to 2.92M.
- **Model fit:** Ridge, Lasso, both SVRs have test/train RMSE ratios of 1.02–1.05, which indicates a reasonable fit.

## Known issues

1. **Scaling cell (Part B, task 8) is incorrect.** It calls `fit_transform` on the test features and on the target separately, which refits the scaler on the wrong data. The scaled arrays are not used later, since each pipeline scales its own input. Remove that cell.
2. **Ridge in task 9 is fit on scaled arrays,** but every later result uses the unscaled `X_Train`. The model from that cell is not used for any result. Remove it or refit on raw data.
3. **The variable `tree` is reused** in the depth loop (task 16), overwriting the earlier model. The final "Decision Tree" row in the comparison is the unlimited-depth tree, which is the intended model, but rename the loop variable to avoid confusion.
4. **LOOCV RMSE** is computed on single-row folds, so its mean and standard deviation are not comparable to the other strategies.
5. **Time Series Split:** the sale dates do not show a clear time trend, so this split tests the method rather than real forecasting.
6. **Random Forest** (tasks 17–18) is referenced in the comparison code but not implemented yet. The code skips it when `rf_search` is missing.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebook/robust_regression.ipynb   # Restart & Run All
streamlit run app.py
```

Put `H_Prediction.csv` in the `data/` folder and update the path in the first code cell.

## Links

- Live Streamlit app: _to be added after deployment_
- Video explanation (5–10 min, face + screen): _to be added_
- Theory PDF: `docs/theory.pdf` _(to be created)_

## Requirements

- Python 3.9+
- pandas, numpy, scikit-learn, matplotlib, seaborn, scipy, joblib, streamlit
