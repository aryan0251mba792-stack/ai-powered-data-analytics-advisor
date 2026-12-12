import io, json
import numpy as np
import pandas as pd
import streamlit as st
from google import genai

st.set_page_config(page_title="AI-Powered Data Analytics Advisor", page_icon="📊", layout="wide")
st.title("📊 AI-Powered Data Analytics Advisor")
st.caption("Upload a CSV or Excel dataset to profile its quality, explore analytical objectives, and receive dataset-specific recommendations powered by Gemini.")

with st.sidebar:
    st.header("Project information")
    st.write("**Student:** Aryan Saxena")
    st.write("**ERP:** 0251MBA792")
    st.write("**Project:** Entrepreneurship and Innovation – Marks Improvement Exercise II")
    st.divider()
    st.subheader("Gemini API")
    try:
        saved_api_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        saved_api_key = ""
    api_key = st.text_input("Gemini API key (optional if configured by the app owner)", value=saved_api_key, type="password", help="For the app owner: configure this as a Streamlit secret instead of committing it to GitHub.")
    model_name = st.selectbox("Gemini model", ["gemini-2.5-flash", "gemini-2.0-flash"], index=0)
    st.caption("AI recommendations require an active Gemini API key and internet access.")

uploaded = st.file_uploader("Upload your dataset", type=["csv", "xlsx", "xls"])
if not uploaded:
    st.info("Upload a CSV or Excel file to begin. You can test the application with the included sample_sales_data.csv.")
    st.markdown("### What this application does")
    c1, c2, c3 = st.columns(3)
    c1.metric("Input formats", "CSV / Excel")
    c2.metric("Data profiling", "Automatic")
    c3.metric("AI engine", "Google Gemini")
    st.stop()

@st.cache_data(show_spinner=False)
def load_data(file_bytes, filename):
    bio = io.BytesIO(file_bytes)
    if filename.lower().endswith(".csv"):
        try:
            return pd.read_csv(bio)
        except UnicodeDecodeError:
            bio.seek(0)
            return pd.read_csv(bio, encoding="latin-1")
    return pd.read_excel(bio)

try:
    df = load_data(uploaded.getvalue(), uploaded.name)
except Exception as e:
    st.error(f"Could not read this file: {e}")
    st.stop()

if df.empty:
    st.error("The uploaded dataset has no rows.")
    st.stop()

rows, cols = df.shape
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
date_like = []
for col in df.columns:
    if col not in numeric_cols:
        parsed = pd.to_datetime(df[col], errors="coerce")
        if len(df[col].dropna()) and parsed.notna().mean() >= 0.7:
            date_like.append(col)

missing = df.isna().sum()
missing_pct = (missing / max(rows, 1) * 100).round(2)
duplicate_rows = int(df.duplicated().sum())

m1, m2, m3, m4 = st.columns(4)
m1.metric("Rows", f"{rows:,}")
m2.metric("Columns", f"{cols:,}")
m3.metric("Missing cells", f"{int(missing.sum()):,}")
m4.metric("Duplicate rows", f"{duplicate_rows:,}")

tab1, tab2, tab3, tab4 = st.tabs(["Dataset profile", "Data quality", "Objectives & variables", "Gemini recommendations"])

with tab1:
    st.subheader("Dataset preview")
    st.dataframe(df.head(20), use_container_width=True)
    st.subheader("Column structure and data types")
    profile = pd.DataFrame({
        "Column": df.columns.astype(str),
        "Detected data type": [str(df[c].dtype) for c in df.columns],
        "Non-null values": [int(df[c].notna().sum()) for c in df.columns],
        "Unique values": [int(df[c].nunique(dropna=True)) for c in df.columns],
        "Missing values": [int(missing[c]) for c in df.columns],
        "Missing (%)": [float(missing_pct[c]) for c in df.columns]
    })
    st.dataframe(profile, use_container_width=True)
    st.subheader("Descriptive statistics")
    st.dataframe(df.describe(include="all").transpose(), use_container_width=True)

with tab2:
    st.subheader("Data quality checks")
    quality = pd.DataFrame({"Missing values": missing, "Missing (%)": missing_pct, "Unique values": df.nunique(dropna=True)})
    st.dataframe(quality, use_container_width=True)
    issues = []
    if missing.sum():
        issues.append(f"{int(missing.sum())} missing cell(s) detected across {int((missing > 0).sum())} column(s).")
    if duplicate_rows:
        issues.append(f"{duplicate_rows} duplicate row(s) detected.")
    constant = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if constant:
        issues.append("Constant or nearly constant columns: " + ", ".join(map(str, constant)))
    if not issues:
        st.success("No missing values, duplicate rows, or constant columns were detected by these basic checks.")
    else:
        for issue in issues:
            st.warning(issue)
    st.markdown("**Preprocessing considerations**")
    st.write("- Review missingness before choosing deletion or imputation; the correct method depends on why values are missing.")
    st.write("- Check duplicate records against the business definition of a unique observation before removing them.")
    st.write("- Validate date formats, inconsistent categories, impossible values, and units with the data owner.")
    st.write("- Scale numerical variables when using distance-based or gradient-based methods where appropriate.")
    if numeric_cols:
        st.markdown("**Potential numerical outliers (IQR rule)**")
        out = []
        for c in numeric_cols:
            s = df[c].dropna()
            if len(s):
                q1, q3 = s.quantile([.25, .75])
                iqr = q3 - q1
                count = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
                out.append({"Column": c, "Potential outliers": count})
        st.dataframe(pd.DataFrame(out), use_container_width=True)

with tab3:
    st.subheader("Analytical objective")
    st.write("Select a target variable if your task involves prediction. For exploratory analysis or segmentation, you can leave it unselected.")
    target_options = ["— No target / exploratory analysis —"] + list(df.columns.astype(str))
    target_choice = st.selectbox("Target variable (optional)", target_options)
    objective = st.selectbox("Primary business objective", [
        "Automatically infer from dataset",
        "Predict a numerical value (regression)",
        "Predict a category or outcome (classification)",
        "Group similar records (clustering / segmentation)",
        "Understand relationships and drivers",
        "Forecast values over time",
        "Detect unusual records (anomaly detection)",
        "Summarise and visualise business performance"
    ])
    target = None if target_choice.startswith("—") else target_choice
    if target:
        st.write(f"**Selected target:** `{target}`")
        st.write("**Potential input variables:** all other columns, subject to leakage checks and business relevance.")
    else:
        st.write("**Potential target candidates:**")
        candidates = []
        for c in df.columns:
            nun = df[c].nunique(dropna=True)
            if 1 < nun < max(20, int(rows * .2)):
                candidates.append(c)
        st.write(", ".join(map(str, candidates[:20])) if candidates else "No obvious low-cardinality target candidates; choose based on the business question.")
    st.caption("The application identifies candidates; the final target and objective should be confirmed using business context.")

with tab4:
    st.subheader("Dataset-specific AI analysis")
    if not api_key:
        st.warning("Enter your Gemini API key in the sidebar to generate dynamic recommendations.")
    if st.button("Generate Gemini recommendations", type="primary", disabled=not bool(api_key)):
        stats = {}
        for c in numeric_cols[:30]:
            s = df[c].replace([np.inf, -np.inf], np.nan).dropna()
            if len(s):
                stats[str(c)] = {
                    "mean": round(float(s.mean()), 4),
                    "median": round(float(s.median()), 4),
                    "std": round(float(s.std()), 4),
                    "min": round(float(s.min()), 4),
                    "max": round(float(s.max()), 4)
                }
        meta = {
            "file_name": uploaded.name,
            "rows": rows,
            "columns": cols,
            "columns_detail": [
                {"name": str(c), "dtype": str(df[c].dtype), "unique": int(df[c].nunique(dropna=True)), "missing": int(missing[c]), "missing_pct": float(missing_pct[c])}
                for c in df.columns
            ],
            "numeric_columns": list(map(str, numeric_cols)),
            "categorical_columns": list(map(str, categorical_cols)),
            "date_like_columns": list(map(str, date_like)),
            "duplicate_rows": duplicate_rows,
            "numeric_summary": stats,
            "selected_objective": objective,
            "selected_target": target
        }
        prompt = f"""
You are a careful business data science advisor. Analyse this dataset metadata and create recommendations that change based on the dataset and selected objective.
Do not claim a model was trained. Do not assume causation. Flag uncertainty and possible target leakage.
DATASET METADATA:
{json.dumps(meta, ensure_ascii=False)}
Return a clear report with these headings:
1. Understanding of the dataset
2. Data quality and preprocessing plan
3. Possible business/analytical objectives (rank by suitability)
4. Recommended algorithms (rank at least 3 where appropriate; include algorithm, task type, why it fits these columns/data characteristics, advantages, limitations, and prerequisites)
5. Best-fit algorithm for each identified objective, with justification
6. Statistical and analytical techniques (e.g. descriptive statistics, correlation with caveats, hypothesis tests where assumptions fit, time-series methods if date data exists, segmentation, visualisation)
7. Business applications and expected outcomes
8. Limitations, risks, and what a human analyst should validate
Be specific to the metadata. If a target is not selected, do not invent one; explain how to choose it. Distinguish prediction, explanation, clustering, forecasting, and anomaly detection.
"""
        try:
            with st.spinner("Gemini is analysing the dataset profile..."):
                client = genai.Client(api_key=api_key)
                response = client.models.generate_content(model=model_name, contents=prompt)
            answer = response.text or "Gemini returned an empty response. Please try again."
            st.session_state["recommendation"] = answer
            st.session_state["recommendation_meta"] = meta
        except Exception as e:
            st.error(f"Gemini request failed: {e}")
    if "recommendation" in st.session_state:
        st.markdown(st.session_state["recommendation"])
        st.download_button("Download AI recommendations (.txt)", st.session_state["recommendation"], file_name="Gemini_Recommendations.txt")
        st.caption("Recommendations are generated from dataset metadata and aggregate statistics. Raw rows are not sent in the prompt.")

st.divider()
st.caption("Academic prototype | Gemini provides advisory recommendations; validate all outputs before making business decisions.")
