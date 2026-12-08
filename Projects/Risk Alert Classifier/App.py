import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay, roc_curve,
                             roc_auc_score, recall_score, precision_score, f1_score,
                             accuracy_score)

st.set_page_config(page_title="Risk Alert Classifier", page_icon="🚨", layout="wide")

DATA_FILE = "Risk_Alert_Classifier_Dataset_4600.csv"
TARGET = "risk_status"
DROP_COLS = ["customer_id", "last_transaction_date"]
TEXT_COLS = ["gender", "region", "employment_type"]

GENDER_OPTIONS = ["Male", "Female", "Other"]
REGION_OPTIONS = ["North", "South", "East", "West", "Central"]
EMPLOYMENT_OPTIONS = ["Salaried", "Self-Employed", "Student", "Unemployed", "Retired"]


def prepare(df):
    """Drop unused columns, fill text blanks and one-hot encode text columns."""
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).copy()
    for col in TEXT_COLS:
        df[col] = df[col].fillna("Unknown")
    return pd.get_dummies(df, columns=TEXT_COLS, drop_first=True, dtype=int)


@st.cache_data
def load_raw():
    return pd.read_csv(DATA_FILE)


@st.cache_resource
def train_model():
    raw = load_raw()
    encoded = prepare(raw)
    X = encoded.drop(columns=TARGET)
    y = encoded[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = Pipeline([
        ("imputer", KNNImputer(n_neighbors=5)),
        ("classifier", RandomForestClassifier(
            n_estimators=100, max_depth=15, min_samples_leaf=2, random_state=42)),
    ])
    model.fit(X_train, y_train)

    return {
        "model": model,
        "columns": list(X.columns),
        "X_test": X_test,
        "y_test": y_test,
    }


def build_customer_row(inputs, columns):
    """Turn one customer's answers into a row with the same columns as training."""
    row = pd.DataFrame([inputs])
    row = prepare(row)
    # Add any dummy columns the customer's answers did not create, filled with 0
    return row.reindex(columns=columns, fill_value=0)


def risk_label(prob, threshold):
    if prob >= threshold:
        return "High Risk", "🔴"
    return "Low Risk", "🟢"


bundle = train_model()
model = bundle["model"]
columns = bundle["columns"]
X_test = bundle["X_test"]
y_test = bundle["y_test"]

st.title("🚨 Risk Alert Classifier")
st.caption("Early-warning system that flags customers likely to default or commit fraud.")

tab_predict, tab_performance, tab_data = st.tabs(
    ["Check a Customer", "Model Performance", "Data Explorer"]
)

with tab_predict:
    st.subheader("Enter customer details")

    with st.sidebar:
        st.header("Decision settings")
        threshold = st.slider(
            "Risk threshold", min_value=0.05, max_value=0.95, value=0.30, step=0.05,
            help="Customers with a risk probability above this value are flagged. "
                 "A lower threshold catches more risky customers but flags more safe ones.",
        )
        st.info("Lower the threshold to reduce missed risky customers (false negatives).")

    left, right = st.columns(2)
    with left:
        st.markdown("**Profile**")
        age = st.number_input("Age", 18, 90, 35)
        gender = st.selectbox("Gender", GENDER_OPTIONS)
        region = st.selectbox("Region", REGION_OPTIONS)
        employment = st.selectbox("Employment type", EMPLOYMENT_OPTIONS)
        income = st.number_input("Annual income (INR)", 0, 10_000_000, 40000, step=1000)
        tenure = st.number_input("Account tenure (months)", 0, 300, 36)

    with right:
        st.markdown("**Credit and behaviour**")
        credit_score = st.number_input("Credit score", 300, 900, 680)
        utilization = st.number_input("Credit utilization ratio", 0.0, 1.5, 0.30, step=0.01)
        missed = st.number_input("Missed payments (last 12 months)", 0, 20, 0)
        late_days = st.number_input("Avg late payment days", 0.0, 60.0, 2.0, step=0.5)
        debt = st.number_input("Debt balance (INR)", 0, 100_000_000, 20000, step=1000)
        spend = st.number_input("Monthly spend (INR)", 0, 1_000_000, 20000, step=500)
        txn_count = st.number_input("Monthly transaction count", 0, 500, 40)
        cash_adv = st.number_input("Cash advances (last 6 months)", 0, 50, 0)
        complaints = st.number_input("Complaints (last 6 months)", 0, 50, 0)
        logins = st.number_input("Failed logins (last 3 months)", 0, 50, 0)

    if st.button("Check risk", type="primary", width="stretch"):
        inputs = {
            "age": age, "gender": gender, "region": region,
            "employment_type": employment, "annual_income_inr": income,
            "credit_score": credit_score, "credit_utilization_ratio": utilization,
            "missed_payments_12m": missed, "avg_late_payment_days": late_days,
            "monthly_transaction_count": txn_count, "monthly_spend_inr": spend,
            "cash_advance_count_6m": cash_adv, "complaints_last_6m": complaints,
            "failed_login_attempts_3m": logins, "account_tenure_months": tenure,
            "debt_balance_inr": debt,
        }
        row = build_customer_row(inputs, columns)
        prob = model.predict_proba(row)[0, 1]
        label, icon = risk_label(prob, threshold)

        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Risk probability", f"{prob:.1%}")
        c2.metric("Threshold", f"{threshold:.0%}")
        c3.metric("Result", f"{icon} {label}")
        st.progress(float(prob))

        if label == "High Risk":
            st.error("Flag this customer for review.")
        else:
            st.success("No alert needed at this threshold.")

with tab_performance:
    st.subheader("How well the model performs on unseen customers")

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{accuracy_score(y_test, pred):.1%}")
    m2.metric("Precision", f"{precision_score(y_test, pred, zero_division=0):.1%}")
    m3.metric("Recall", f"{recall_score(y_test, pred):.1%}")
    m4.metric("F1-Score", f"{f1_score(y_test, pred):.3f}")
    m5.metric("AUC-ROC", f"{roc_auc_score(y_test, proba):.3f}")

    st.caption("Metrics use the test set (20% of customers) at the threshold chosen in the sidebar.")

    col_cm, col_roc = st.columns(2)
    with col_cm:
        cm = confusion_matrix(y_test, pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay(cm, display_labels=["Low Risk", "High Risk"]).plot(
            ax=ax, cmap="Blues", colorbar=False)
        ax.set_title("Confusion matrix")
        st.pyplot(fig)
        tn, fp, fn, tp = cm.ravel()
        st.write(f"**Missed risky customers (false negatives):** {fn}")
        st.write(f"**Safe customers flagged (false positives):** {fp}")

    with col_roc:
        fpr, tpr, _ = roc_curve(y_test, proba)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr, tpr, label=f"Random Forest (AUC = {roc_auc_score(y_test, proba):.3f})")
        ax.plot([0, 1], [0, 1], "k--", label="Random guess")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate (Recall)")
        ax.set_title("ROC curve")
        ax.legend(loc="lower right")
        st.pyplot(fig)


with tab_data:
    raw = load_raw()
    st.subheader("Dataset overview")

    d1, d2, d3 = st.columns(3)
    d1.metric("Customers", f"{len(raw):,}")
    d2.metric("High-risk share", f"{raw[TARGET].mean():.1%}")
    d3.metric("Columns with blanks", int((raw.isnull().sum() > 0).sum()))

    st.markdown("**Risk status by region**")
    by_region = raw.groupby("region")[TARGET].mean().sort_values(ascending=False)
    st.bar_chart(by_region.rename("High-risk share"))

    st.markdown("**Sample of the data**")
    st.dataframe(raw.head(50), width="stretch")