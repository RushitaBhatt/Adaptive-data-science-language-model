"""
ADSLM Web App
--------------
Streamlit interface for the Adaptive Data Science Language Model pipeline.
Upload a CSV, pick a target column (or none for unsupervised), and get
dataset analysis, model recommendations, evaluation results, and a
downloadable PDF report — all in the browser.
"""

import io
import tempfile
import os

import pandas as pd
import streamlit as st

from adslm import PipelineOrchestrator

st.set_page_config(page_title="ADSLM — Adaptive Data Science Language Model", layout="wide")

st.title("Adaptive Data Science Language Model")
st.caption("Upload a dataset. Get automatic analysis, model recommendations, and a PDF report.")

# ---------------------------------------------------------------------- #
# Sidebar — inputs
# ---------------------------------------------------------------------- #
with st.sidebar:
    st.header("1. Upload your data")
    uploaded_file = st.file_uploader("CSV file", type=["csv"])

    df = None
    target_column = None
    run_eval = True

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success(f"Loaded {df.shape[0]} rows × {df.shape[1]} columns")

        st.header("2. Choose target column")
        target_column = st.selectbox(
            "Target column (leave as 'None' for clustering/unsupervised)",
            options=["None"] + list(df.columns),
        )
        target_column = None if target_column == "None" else target_column

        st.header("3. Options")
        run_eval = st.checkbox("Train & evaluate top models", value=True)

        run_button = st.button("Run ADSLM Pipeline", type="primary", use_container_width=True)
    else:
        run_button = False
        st.info("Upload a CSV to get started.")

# ---------------------------------------------------------------------- #
# Main panel — results
# ---------------------------------------------------------------------- #
if df is not None:
    st.subheader("Data Preview")
    st.dataframe(df.head(10), use_container_width=True)

if run_button and df is not None:
    with st.spinner("Analyzing dataset, scoring models, and generating report..."):
        tmp_pdf = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        tmp_pdf.close()

        orchestrator = PipelineOrchestrator(
            df, target_column=target_column,
            output_report_path=tmp_pdf.name,
            run_evaluation=run_eval,
        )
        results = orchestrator.run()

    st.success("Pipeline complete.")

    # --- Recommendations ---
    st.subheader("Model Recommendations")
    for i, rec in enumerate(results["recommendations"], 1):
        with st.expander(f"{i}. {rec['model']}  —  Score: {rec['score']}/100  ({rec['confidence']})",
                          expanded=(i == 1)):
            for reason in rec["reasoning"]:
                st.write(f"- {reason}")

    # --- Evaluation ---
    if results["evaluation_results"]:
        st.subheader("Evaluation Results")
        eval_df = pd.DataFrame(results["evaluation_results"]).T
        st.dataframe(eval_df, use_container_width=True)

    # --- Data quality ---
    st.subheader("Data Quality Summary")
    quality = results["analysis_results"].get("quality", {})
    col1, col2, col3 = st.columns(3)
    col1.metric("Duplicate Rows", f"{quality.get('duplicate_pct', 0)}%")
    col2.metric("Constant Columns", len(quality.get("constant_columns", [])))
    col3.metric("High-Missing Columns", len(quality.get("high_missing_columns", [])))

    # --- Download report ---
    st.subheader("Download Report")
    with open(tmp_pdf.name, "rb") as f:
        st.download_button(
            label="Download PDF Report",
            data=f.read(),
            file_name="adslm_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    # --- Download processed data ---
    processed_csv = results["processed_df"].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Preprocessed CSV",
        data=processed_csv,
        file_name="processed_data.csv",
        mime="text/csv",
        use_container_width=True,
    )

    os.unlink(tmp_pdf.name)
