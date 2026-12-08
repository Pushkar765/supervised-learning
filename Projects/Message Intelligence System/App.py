from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATA_PATH = Path(__file__).parent / "Message_Intelligence_Dataset.csv"
TARGET = "spam_label"
DROP_COLS = ["message_id", "message_text", "timestamp", TARGET]
KEYWORD_COLS = ["spam_keyword_score", "legit_keyword_score"]
LABELS = {0: "Legitimate", 1: "Spam"}

st.set_page_config(page_title="Message Intelligence System", page_icon="📨", layout="wide")


@st.cache_data(show_spinner="Loading dataset...")
def load_data():
    return pd.read_csv(DATA_PATH)


def build_model(name: str):
    if name == "KNN":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             KNeighborsClassifier(n_neighbors=k_value))
    if name == "SVM linear":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             SVC(kernel="linear", C=1.0))
    if name == "SVM RBF":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             SVC(kernel="rbf", C=1.0, gamma="scale"))
   
    return make_pipeline(SimpleImputer(strategy="median"), GaussianNB())


@st.cache_resource(show_spinner="Training models...")
def train_all(use_keywords: bool, k: int):
    """Fit every model on the same stratified 80/20 split used in the notebook."""
    df = load_data()
    X = df.drop(columns=DROP_COLS)
    if not use_keywords:
        X = X.drop(columns=KEYWORD_COLS)
    y = df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        "KNN": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             KNeighborsClassifier(n_neighbors=k)),
        "SVM linear": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                    SVC(kernel="linear", C=1.0)),
        "SVM RBF": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 SVC(kernel="rbf", C=1.0, gamma="scale")),
        "Naive Bayes": make_pipeline(SimpleImputer(strategy="median"), GaussianNB()),
    }
    rows, fitted, cms = [], {}, {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        fitted[name] = model
        cms[name] = confusion_matrix(y_te, pred)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_te, pred),
            "Precision": precision_score(y_te, pred, zero_division=0),
            "Recall": recall_score(y_te, pred, zero_division=0),
            "F1": f1_score(y_te, pred, zero_division=0),
        })
    metrics = pd.DataFrame(rows)
    return fitted, metrics, cms, list(X.columns), X



st.sidebar.header("Settings")
model_name = st.sidebar.selectbox("Model", ["KNN", "SVM linear", "SVM RBF", "Naive Bayes"], index=3)
k_value = st.sidebar.slider("K (for KNN)", 1, 31, 5, step=2)
use_keywords = st.sidebar.checkbox(
    "Use keyword scores", value=True,
    help="The keyword scores almost determine the label in this dataset. "
         "Turn this off to see performance on the harder, non-keyword signal.")

fitted, metrics, cms, feature_cols, X_all = train_all(use_keywords, k_value)
model = fitted[model_name]


st.title("📨 Message Intelligence System")
st.caption("Classify a message as Legitimate or Spam from its numerical features.")

tab_predict, tab_eval, tab_data = st.tabs(["Predict", "Model evaluation", "Dataset"])


with tab_predict:
    st.subheader("Enter message features")
    medians = X_all.median()
    cols = st.columns(3)
    inputs = {}
    for i, col in enumerate(feature_cols):
        with cols[i % 3]:
            lo, hi = float(X_all[col].min()), float(X_all[col].max())
            default = float(medians[col]) if pd.notna(medians[col]) else 0.0
            if float(X_all[col].dropna().round().eq(X_all[col].dropna()).all()):
                inputs[col] = st.number_input(col, min_value=lo, max_value=hi,
                                              value=float(round(default)), step=1.0)
            else:
                inputs[col] = st.number_input(col, min_value=lo, max_value=hi,
                                              value=default, step=0.1)

    if st.button("Classify message", type="primary"):
        row = pd.DataFrame([inputs])[feature_cols]
        pred = int(model.predict(row)[0])
        st.success(f"Prediction: **{LABELS[pred]}**  (model: {model_name})")

        if hasattr(model, "predict_proba"):
            p_spam = float(model.predict_proba(row)[0, 1])
            st.metric("Probability of Spam", f"{p_spam:.1%}")
            st.progress(p_spam)
        else:
            score = float(model.decision_function(row)[0])
            st.metric("SVM decision score (positive = Spam)", f"{score:.3f}")
            st.caption("SVMs fit without probability estimates, so the margin distance is shown instead.")


with tab_eval:
    st.subheader("Test-set performance (20% holdout, stratified)")
    st.dataframe(metrics.set_index("Model").style.format("{:.3f}"))

    st.subheader(f"Confusion matrix: {model_name}")
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ConfusionMatrixDisplay(cms[model_name], display_labels=["Legit", "Spam"]).plot(ax=ax, colorbar=False)
    ax.set_title(model_name)
    st.pyplot(fig)
    plt.close(fig)

    if use_keywords:
        st.info("With keyword scores included, most models score near 1.0. "
                "Untick *Use keyword scores* in the sidebar to test without them.")


with tab_data:
    df = load_data()
    st.subheader("Dataset preview")
    st.dataframe(df.head(50))
    c1, c2 = st.columns(2)
    c1.metric("Messages", f"{len(df):,}")
    c2.metric("Spam rate", f"{df[TARGET].mean():.1%}")
    st.write("Missing values per column:")
    st.dataframe(df.isnull().sum().rename("missing").to_frame())