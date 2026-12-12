# AI-Powered Data Analytics Advisor

Academic project: Entrepreneurship and Innovation – Marks Improvement Exercise II  
Student: Aryan Saxena | ERP: 0251MBA792

## Features
- CSV and Excel upload
- Automatic row/column, data-type, missing-value, uniqueness and duplicate profiling
- Descriptive statistics and basic IQR outlier screening
- Target-variable and analytical-objective selection
- Dataset-specific Gemini recommendations
- Downloadable AI recommendation text

## Run locally
1. Install Python 3.10 or newer.
2. Run `pip install -r requirements.txt`.
3. Run `streamlit run app.py`.
4. Enter a Gemini API key in the sidebar or configure `GEMINI_API_KEY` in Streamlit secrets.

Get an API key from Google AI Studio: https://aistudio.google.com/app/apikey

## Deploy
Deploy this repository on Streamlit Community Cloud with `app.py` as the entrypoint. In **Advanced settings / Secrets**, optionally add:

```toml
GEMINI_API_KEY = "your-key"
```

Official deployment guide: https://docs.streamlit.io/deploy
