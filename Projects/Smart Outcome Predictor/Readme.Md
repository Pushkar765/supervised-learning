# Smart Outcome Predictor

An ensemble machine learning project that predicts two outcomes for students on an online course platform:

- **Classification:** whether a student will complete the course (`completion_status`: 0 = Not Completed, 1 = Completed)
- **Regression:** the student's final performance score (`final_score`, 0–100)

The project compares bagging, boosting, voting, and stacking, and recommends a model for each task.

## Project contents

| File | Description |
|---|---|
| `Smart_Outcome_Predictor.ipynb` | Full analysis: theory, data preparation, all models, evaluation, and conclusions |
| `app.py` | Streamlit app to predict outcomes for a new student and compare models |
| `Smart_Outcome_Predictor_Dataset.csv` | Dataset of 5,200 students with 19 columns |
| `requirements.txt` | Python packages needed to run the app |

## Dataset

Each row is one student in one course.

- **Demographics:** `age`, `country_region`, `education_background`
- **Course:** `course_level`, `course_category`, `course_start_date`, `week_of_year`
- **Device:** `device_type`
- **Engagement:** `sessions`, `time_spent_hours`, `videos_watched`, `quiz_attempts`, `assignments_submitted`, `forum_posts`, `attendance_rate`
- **Assessment:** `avg_quiz_score`
- **Targets:** `completion_status` and `final_score`

`student_id` and `course_start_date` are dropped. The two target columns are excluded from the features for both tasks, because each is recorded at the end of the course and would leak the answer.

Some values are missing: `time_spent_hours` (112), `avg_quiz_score` (81), and `attendance_rate` (80). They are filled with the median (numeric) or most frequent value (categorical) inside each model pipeline, fitted on training data only.

## Method

- **Split:** 80% train, 20% test (`random_state=42`). The classification split is stratified on `completion_status`.
- **Preprocessing:** median/mode imputation, one-hot encoding of categorical columns, and standard scaling for Logistic Regression and Ridge. Tree models do not need scaling.
- **Models:**
  - Single decision tree (baseline)
  - Bagging (100 trees)
  - AdaBoost (decision stumps for classification, depth-3 trees for regression)
  - XGBoost
  - Voting: hard and soft (Classification)
  - Stacking: Logistic Regression meta-learner (classification) and Ridge meta-learner (regression)

## Results (test set)

**Classification (`completion_status`)**

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| **Stacking** | **0.745** | **0.632** | **0.795** |
| Voting (soft) | 0.738 | 0.623 | 0.787 |
| Voting (hard) | 0.736 | 0.616 | n/a |
| XGBoost | 0.723 | 0.607 | 0.771 |
| AdaBoost | 0.730 | 0.601 | 0.787 |
| Bagging | 0.714 | 0.595 | 0.760 |
| Single decision tree | 0.629 | 0.515 | 0.608 |

**Regression (`final_score`)**

| Model | RMSE | MAE | R² |
|---|---|---|---|
| **Stacking** | **9.72** | **7.82** | **0.494** |
| XGBoost | 9.92 | 8.01 | 0.473 |
| Bagging | 10.01 | 8.02 | 0.464 |
| AdaBoost | 10.41 | 8.46 | 0.420 |
| Single decision tree | 14.25 | 11.20 | −0.086 |

**Recommendation:** Use the stacking models for both tasks. For a simpler deployment, XGBoost is a close second on regression.

**Business use:** At the default 0.5 threshold, the stacking classifier identifies about 58% of students who will complete (recall 0.585). About 69% of students it flags as likely to complete do complete (precision 0.689). It works best for prioritising outreach to students predicted not to complete.

## Limitations

- Results come from a single 80/20 split with fixed hyperparameters. The ranking among the top models is close and could change with tuning or a different split.
- The stacking regression lead over XGBoost is about 0.2 RMSE points. Cross-validation has not been run on the stacking models.
- Hard voting returns labels only, so its ROC-AUC is not defined.
- About 37.5% of students completed, so use F1 and ROC-AUC alongside accuracy.

## How to run

### 1. Notebook

Requires Python 3.10+ and Jupyter.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
jupyter notebook Smart_Outcome_Predictor.ipynb
```

Keep the CSV in the same folder as the notebook. Run **Kernel → Restart & Run All**.

### 2. Streamlit app

```bash
pip install -r requirements.txt
streamlit run app.py
```

Keep `app.py` and `Smart_Outcome_Predictor_Dataset.csv` in the same folder. The first load trains all models, which takes about a minute. Results are cached after that.

## Links

- Live app: _add Streamlit URL after deployment_
- Video explanation (face + screen): _add Google Drive or YouTube unlisted link_

## Author

Bhatti Pushkar
