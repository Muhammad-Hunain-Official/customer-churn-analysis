"""
Customer Churn EDA Dashboard
Run with: streamlit run churn_dashboard.py
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

sns.set_theme(style="whitegrid")

st.set_page_config(
    page_title="Customer Churn Dashboard",
    page_icon="📊",
    layout="wide",
)

# ----------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------

@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"})
    return df


st.sidebar.title("⚙️ Data")
uploaded_file = st.sidebar.file_uploader("Upload Customer-Churn.csv", type="csv")

default_path = "Customer-Churn.csv"
if uploaded_file is not None:
    df = load_data(uploaded_file)
elif __import__("os").path.exists(default_path):
    df = load_data(default_path)
else:
    st.warning("Upload the Customer-Churn.csv file from the sidebar to get started.")
    st.stop()

# ----------------------------------------------------------------------
# Sidebar filters
# ----------------------------------------------------------------------

st.sidebar.title("🔍 Filters")

contract_opts = st.sidebar.multiselect(
    "Contract type", options=sorted(df["Contract"].unique()), default=list(df["Contract"].unique())
)
gender_opts = st.sidebar.multiselect(
    "Gender", options=sorted(df["gender"].unique()), default=list(df["gender"].unique())
)
internet_opts = st.sidebar.multiselect(
    "Internet service", options=sorted(df["InternetService"].unique()), default=list(df["InternetService"].unique())
)
tenure_range = st.sidebar.slider(
    "Tenure (months)", int(df["tenure"].min()), int(df["tenure"].max()),
    (int(df["tenure"].min()), int(df["tenure"].max()))
)

filtered = df[
    df["Contract"].isin(contract_opts)
    & df["gender"].isin(gender_opts)
    & df["InternetService"].isin(internet_opts)
    & df["tenure"].between(*tenure_range)
]

st.sidebar.caption(f"Showing {len(filtered):,} of {len(df):,} rows")

# ----------------------------------------------------------------------
# Header + KPIs
# ----------------------------------------------------------------------

st.title("📊 Customer Churn Dashboard")
st.caption("Interactive EDA for the Telco Customer Churn dataset")

churn_rate = (filtered["Churn"] == "Yes").mean() * 100 if len(filtered) else 0
avg_tenure = filtered["tenure"].mean() if len(filtered) else 0
avg_monthly = filtered["MonthlyCharges"].mean() if len(filtered) else 0
missing_total = int(filtered.isnull().sum().sum())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Customers", f"{len(filtered):,}")
k2.metric("Churn Rate", f"{churn_rate:.1f}%")
k3.metric("Avg. Tenure (months)", f"{avg_tenure:.1f}")
k4.metric("Avg. Monthly Charges", f"${avg_monthly:.2f}")

st.divider()

# ----------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------

tab_overview, tab_churn, tab_demo, tab_tenure, tab_services = st.tabs(
    ["🗂️ Overview", "📈 Churn Distribution", "👥 Demographics", "⏱️ Tenure & Charges", "🛠️ Services"]
)

# --- Overview ---
with tab_overview:
    st.subheader("Data Preview")
    st.dataframe(filtered.head(30), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Data Types & Nulls")
        info_df = pd.DataFrame({
            "dtype": filtered.dtypes.astype(str),
            "missing": filtered.isnull().sum(),
        })
        st.dataframe(info_df, use_container_width=True)

    with c2:
        st.subheader("Summary Statistics")
        st.dataframe(filtered.describe(include="all").transpose(), use_container_width=True)

    c3, c4, c5 = st.columns(3)
    c3.metric("Missing Values", f"{missing_total:,}")
    c4.metric("Duplicate Rows", f"{filtered.duplicated().sum():,}")
    c5.metric("Duplicate Customer IDs", f"{filtered['customerID'].duplicated().sum():,}")

# --- Churn distribution ---
with tab_churn:
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Churn Count")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.countplot(data=filtered, x="Churn", ax=ax)
        for container in ax.containers:
            ax.bar_label(container)
        st.pyplot(fig)

    with c2:
        st.subheader("Churn Percentage")
        gb = filtered.groupby("Churn").size()
        fig, ax = plt.subplots(figsize=(5, 5))
        if len(gb):
            ax.pie(gb, labels=gb.index, autopct="%1.1f%%", startangle=90)
        st.pyplot(fig)

    st.subheader("Churn by Contract Type")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.countplot(data=filtered, x="Contract", hue="Churn", ax=ax)
    for container in ax.containers:
        ax.bar_label(container)
    st.pyplot(fig)

# --- Demographics ---
with tab_demo:
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Churn by Gender")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=filtered, x="gender", hue="Churn", ax=ax)
        for container in ax.containers:
            ax.bar_label(container)
        st.pyplot(fig)

    with c2:
        st.subheader("Churn by Senior Citizen")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=filtered, x="SeniorCitizen", hue="Churn", ax=ax)
        for container in ax.containers:
            ax.bar_label(container)
        st.pyplot(fig)

# --- Tenure & charges ---
with tab_tenure:
    st.subheader("Tenure Distribution")
    stack = st.checkbox("Stack by churn", value=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.histplot(
        data=filtered, x="tenure", bins=30, hue="Churn", ax=ax,
        multiple="stack" if stack else "layer"
    )
    st.pyplot(fig)

    st.subheader("Monthly Charges vs. Tenure")
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.scatterplot(data=filtered, x="tenure", y="MonthlyCharges", hue="Churn", alpha=0.6, ax=ax)
    st.pyplot(fig)

# --- Services ---
with tab_services:
    st.subheader("Service Features vs. Churn")

    service_columns = [
        "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    available_cols = [c for c in service_columns if c in filtered.columns]

    selected_cols = st.multiselect(
        "Choose service columns to display", options=available_cols, default=available_cols
    )

    if selected_cols:
        n_cols = 3
        n_rows = -(-len(selected_cols) // n_cols)  # ceil division
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4.5 * n_rows))
        axes = axes.flat if hasattr(axes, "flat") else [axes]

        for ax, col in zip(axes, selected_cols):
            sns.countplot(data=filtered, x=col, hue="Churn", ax=ax)
            ax.set_title(col, fontsize=11)
            for container in ax.containers:
                ax.bar_label(container, fontsize=7)

        for ax in list(axes)[len(selected_cols):]:
            ax.axis("off")

        plt.tight_layout()
        st.pyplot(fig)
    else:
        st.info("Select at least one service column above.")

st.divider()
st.caption("Built with Streamlit • pandas • matplotlib • seaborn")