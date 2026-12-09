import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor,
                              BaggingClassifier, BaggingRegressor,
                              RandomForestClassifier, RandomForestRegressor,
                              StackingClassifier, StackingRegressor,
                              VotingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

st.set_page_config(page_title="Smart Outcome Predictor", page_icon="🎓", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "Smart_Outcome_Predictor_Dataset.csv")

TARGET_CLF = "completion_status"
TARGET_REG = "final_score"
ID_COLS = ["student_id", "course_start_date"]
CAT_COLS = ["country_region", "device_type", "education_background",
            "course_level", "course_category"]
XGB_PARAMS = dict(n_estimators=400, learning_rate=0.05, max_depth=4,
                  subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=42)


@st.cache_data(show_spinner=False)
def load_data():
    return pd.read_csv(DATA_PATH)


def make_preprocessor(num_cols, scale=False):
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CAT_COLS),
    ])


def build_pipe(model, num_cols, scale=False):
    return make_pipeline(make_preprocessor(num_cols, scale), model)


def clf_models(num_cols):
    base = [
        ("lr", build_pipe(LogisticRegression(max_iter=1000), num_cols, scale=True)),
        ("rf", build_pipe(RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                 n_jobs=-1, random_state=42), num_cols)),
        ("xgb", build_pipe(XGBClassifier(eval_metric="logloss", **XGB_PARAMS), num_cols)),
    ]
    return {
        "Single Decision Tree": build_pipe(DecisionTreeClassifier(random_state=42), num_cols),
        "Bagging": build_pipe(BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=42),
            n_estimators=100, n_jobs=-1, random_state=42), num_cols),
        "AdaBoost": build_pipe(AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=42),
            n_estimators=200, learning_rate=0.5, random_state=42), num_cols),
        "XGBoost": build_pipe(XGBClassifier(eval_metric="logloss", **XGB_PARAMS), num_cols),
        "Voting (soft)": VotingClassifier(estimators=base, voting="soft"),
        "Stacking": StackingClassifier(estimators=base,
                                       final_estimator=LogisticRegression(max_iter=1000),
                                       cv=5, n_jobs=-1),
    }


def reg_models(num_cols):
    base = [
        ("ridge", build_pipe(Ridge(alpha=1.0), num_cols, scale=True)),
        ("rf", build_pipe(RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                                n_jobs=-1, random_state=42), num_cols)),
        ("xgb", build_pipe(XGBRegressor(**XGB_PARAMS), num_cols)),
    ]
    return {
        "Single Decision Tree": build_pipe(DecisionTreeRegressor(random_state=42), num_cols),
        "Bagging": build_pipe(BaggingRegressor(
            estimator=DecisionTreeRegressor(random_state=42),
            n_estimators=100, n_jobs=-1, random_state=42), num_cols),
        "AdaBoost": build_pipe(AdaBoostRegressor(
            estimator=DecisionTreeRegressor(max_depth=3, random_state=42),
            n_estimators=200, learning_rate=0.1, random_state=42), num_cols),
        "XGBoost": build_pipe(XGBRegressor(**XGB_PARAMS), num_cols),
        "Stacking": StackingRegressor(estimators=base, final_estimator=Ridge(alpha=1.0),
                                      cv=5, n_jobs=-1),
    }


@st.cache_resource(show_spinner=False)
def train_all():
    data = load_data()
    X = data.drop(columns=ID_COLS + [TARGET_CLF, TARGET_REG])
    num_cols = [c for c in X.columns if c not in CAT_COLS]

    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
        X, data[TARGET_CLF], test_size=0.2, random_state=42, stratify=data[TARGET_CLF])
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(
        X, data[TARGET_REG], test_size=0.2, random_state=42)

    clf_results, clf_fitted = {}, {}
    for name, m in clf_models(num_cols).items():
        m.fit(Xc_tr, yc_tr)
        clf_fitted[name] = m
        pred = m.predict(Xc_te)
        try:
            proba = m.predict_proba(Xc_te)[:, 1]
            auc = roc_auc_score(yc_te, proba)
        except AttributeError:
            auc = np.nan
        clf_results[name] = {
            "Accuracy": accuracy_score(yc_te, pred),
            "Precision": precision_score(yc_te, pred),
            "Recall": recall_score(yc_te, pred),
            "F1": f1_score(yc_te, pred),
            "ROC-AUC": auc,
        }

    reg_results, reg_fitted = {}, {}
    for name, m in reg_models(num_cols).items():
        m.fit(Xr_tr, yr_tr)
        reg_fitted[name] = m
        pred = m.predict(Xr_te)
        reg_results[name] = {
            "MAE": mean_absolute_error(yr_te, pred),
            "RMSE": np.sqrt(mean_squared_error(yr_te, pred)),
            "R2": r2_score(yr_te, pred),
        }

    return {
        "X": X, "num_cols": num_cols,
        "clf_fitted": clf_fitted, "clf_results": pd.DataFrame(clf_results).T,
        "reg_fitted": reg_fitted, "reg_results": pd.DataFrame(reg_results).T,
        "Xc_te": Xc_te, "yc_te": yc_te, "Xr_te": Xr_te, "yr_te": yr_te,
    }


data = load_data()
X_all = data.drop(columns=ID_COLS + [TARGET_CLF, TARGET_REG])

st.title("🎓 Smart Outcome Predictor")
st.caption("Ensemble models predicting whether a student completes an online course "
           "(classification) and their final score (regression).")

tab_predict, tab_compare, tab_data = st.tabs(["Predict a student", "Model comparison", "Dataset"])

with tab_predict:
    st.subheader("Enter student details")
    task = st.radio("Task", ["Completion (classification)", "Final score (regression)"],
                    horizontal=True)
    model_names = ["Stacking", "XGBoost", "AdaBoost", "Bagging", "Voting (soft)", "Single Decision Tree"]

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age", 16, 45, 24)
            country = st.selectbox("Country / region", sorted(X_all["country_region"].unique()))
            device = st.selectbox("Device", sorted(X_all["device_type"].unique()))
            education = st.selectbox("Education", sorted(X_all["education_background"].unique()))
        with c2:
            level = st.selectbox("Course level", sorted(X_all["course_level"].unique()))
            category = st.selectbox("Course category", sorted(X_all["course_category"].unique()))
            week = st.number_input("Week of year (1–52)", 1, 52, 26)
            sessions = st.number_input("Sessions", 0, 100, 19)
            time_spent = st.number_input("Time spent (hours)", 0.0, 80.0, 18.0, step=0.5)
        with c3:
            videos = st.number_input("Videos watched", 0, 200, 26)
            quizzes = st.number_input("Quiz attempts", 0, 25, 7)
            assignments = st.number_input("Assignments submitted", 0, 15, 4)
            forum = st.number_input("Forum posts", 0, 10, 2)
            quiz_score = st.number_input("Average quiz score", 0.0, 100.0, 67.0, step=0.5)
            attendance = st.slider("Attendance rate", 0.0, 1.0, 0.85, step=0.01)
        model_choice = st.selectbox("Model", model_names)
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        with st.spinner("Loading models (first run trains all models, ~1 minute)..."):
            bundle = train_all()
        row = pd.DataFrame([{
            "age": age, "country_region": country, "device_type": device,
            "education_background": education, "course_level": level,
            "course_category": category, "week_of_year": week, "sessions": sessions,
            "time_spent_hours": time_spent, "videos_watched": videos,
            "quiz_attempts": quizzes, "assignments_submitted": assignments,
            "forum_posts": forum, "avg_quiz_score": quiz_score,
            "attendance_rate": attendance,
        }])[bundle["X"].columns]

        if task.startswith("Completion"):
            model = bundle["clf_fitted"][model_choice]
            proba = model.predict_proba(row)[0, 1]
            label = "Likely to complete" if proba >= 0.5 else "Unlikely to complete"
            st.metric("Completion probability", f"{proba:.1%}", label)
            st.progress(float(proba))
            st.caption("Probabilities come from the model's predict_proba. "
                       "Hard voting is not offered here because it returns labels only.")
        else:
            model = bundle["reg_fitted"][model_choice]
            score = float(np.clip(model.predict(row)[0], 0, 100))
            st.metric("Predicted final score", f"{score:.1f} / 100")
            st.caption("Clipped to the 0–100 range the course uses.")

with tab_compare:
    st.subheader("Test-set performance (20% hold-out, same split as the notebook)")
    with st.spinner("Training models..."):
        bundle = train_all()

    left, right = st.columns(2)
    with left:
        st.markdown("**Classification: completion_status**")
        clf_table = bundle["clf_results"].sort_values("F1", ascending=False).round(3)
        st.dataframe(clf_table, width='stretch')
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(clf_table.index, clf_table["F1"])
        ax.invert_yaxis()
        ax.set_xlabel("Test F1")
        ax.set_title("F1 by model (higher is better)")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("**Regression: final_score**")
        reg_table = bundle["reg_results"].sort_values("RMSE").round(3)
        st.dataframe(reg_table, width='stretch')
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(reg_table.index, reg_table["RMSE"])
        ax.invert_yaxis()
        ax.set_xlabel("Test RMSE (score points)")
        ax.set_title("RMSE by model (lower is better)")
        st.pyplot(fig)
        plt.close(fig)

    best = bundle["reg_fitted"]["Stacking"]
    pred = best.predict(bundle["Xr_te"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(bundle["yr_te"], pred, alpha=0.4)
    lo = float(min(bundle["yr_te"].min(), pred.min()))
    hi = float(max(bundle["yr_te"].max(), pred.max()))
    ax.plot([lo, hi], [lo, hi], "r--", label="Perfect prediction")
    ax.set_xlabel("Actual final_score")
    ax.set_ylabel("Predicted final_score")
    ax.set_title("Stacking regressor: actual vs predicted")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    st.info("Stacking is the best model on both tasks. Its regression lead over XGBoost "
            "is small, so XGBoost is a strong, simpler alternative.")

with tab_data:
    st.subheader("Dataset preview")
    st.write(f"{data.shape[0]:,} students, {data.shape[1]} columns")
    st.dataframe(data.head(50), width='stretch')
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Completion rate**")
        st.bar_chart(data[TARGET_CLF].value_counts(normalize=True).rename({0: "Not completed", 1: "Completed"}))
    with c2:
        st.markdown("**Missing values**")
        st.dataframe(data.isnull().sum()[lambda s: s > 0].rename("missing"))