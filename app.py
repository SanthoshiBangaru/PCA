import os
import pandas as pd
import streamlit as st

from utils.data_loader import load_dataset
from utils.preprocessing import preprocess_data
from utils.pca_analysis import run_pca

from utils.visualizations import (
    variance_plot,
    cumulative_variance_plot,
    pca_scatter,
    loadings_heatmap
)

st.set_page_config(
    page_title="PCA Analysis Studio",
    page_icon="📉",
    layout="wide"
)

# ---------- CSS ----------

st.markdown("""
<style>

.stApp{
background-color:#0f172a;
}

.block-container{
padding-top:1rem;
}

div[data-testid="metric-container"]{
background:#1e293b;
padding:15px;
border-radius:15px;
border:1px solid #334155;
}

</style>
""", unsafe_allow_html=True)

# ---------- HEADER ----------

st.title("📉 PCA Analysis Studio")

st.caption(
"Principal Component Analysis for Dimensionality Reduction"
)

# ---------- SIDEBAR ----------

st.sidebar.header(
"⚙ Configuration"
)

dataset_choice = st.sidebar.selectbox(
"Dataset",
[
    "Iris",
    "Wine",
    "Breast Cancer",
    "Upload CSV"
]
)

uploaded_file = None

if dataset_choice == "Upload CSV":

    uploaded_file = st.sidebar.file_uploader(
        "Upload Dataset",
        type=["csv"]
    )

scaler_type = st.sidebar.selectbox(
    "Scaling",
    [
        "StandardScaler",
        "MinMaxScaler",
        "None"
    ]
)

run_btn = st.sidebar.button(
    "🚀 Run PCA"
)

# ---------- DATA ----------

df = load_dataset(
    dataset_choice,
    uploaded_file
)

if df is not None:

    st.subheader(
        "Dataset Preview"
    )

    st.dataframe(df.head())

    c1,c2,c3 = st.columns(3)

    c1.metric(
        "Rows",
        df.shape[0]
    )

    c2.metric(
        "Columns",
        df.shape[1]
    )

    c3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    X, feature_names = preprocess_data(
        df,
        scaler_type
    )

    max_components = min(
        X.shape[0],
        X.shape[1]
    )

    n_components = st.sidebar.slider(
        "Components",
        2,
        max_components,
        min(5,max_components)
    )

    if run_btn:

        pca, transformed = run_pca(
            X,
            n_components
        )

        os.makedirs(
            "data",
            exist_ok=True
        )

        pca_df = pd.DataFrame(
            transformed,
            columns=[
                f"PC{i+1}"
                for i in range(
                    transformed.shape[1]
                )
            ]
        )

        pca_df.to_csv(
            "data/pca_transformed.csv",
            index=False
        )

        st.success(
            "PCA dataset saved to data/pca_transformed.csv"
        )

        st.subheader(
            "PCA Metrics"
        )

        total_variance = (
            pca.explained_variance_ratio_.sum()
        )

        st.metric(
            "Total Explained Variance",
            f"{total_variance:.2%}"
        )

        st.subheader(
            "Explained Variance"
        )

        st.plotly_chart(
            variance_plot(pca),
            use_container_width=True
        )

        st.subheader(
            "Cumulative Variance"
        )

        st.plotly_chart(
            cumulative_variance_plot(pca),
            use_container_width=True
        )

        if transformed.shape[1] >= 2:

            st.subheader(
                "PCA Projection"
            )

            st.plotly_chart(
                pca_scatter(transformed),
                use_container_width=True
            )

        st.subheader(
            "Feature Contribution Heatmap"
        )

        st.plotly_chart(
            loadings_heatmap(
                pca,
                feature_names
            ),
            use_container_width=True
        )

        st.subheader(
            "Transformed Dataset"
        )

        st.dataframe(
            pca_df.head()
        )

        csv = pca_df.to_csv(
            index=False
        )

        st.download_button(
            "📥 Download PCA Dataset",
            csv,
            "pca_dataset.csv",
            "text/csv"
        )