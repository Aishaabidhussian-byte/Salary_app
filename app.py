from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Employee Salary Predictor", page_icon=None, layout="centered")

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS = {
    "model": BASE_DIR / "salary_model.joblib",
    "encoder": BASE_DIR / "encoder.joblib",
    "scaler": BASE_DIR / "scaler.joblib",
}
CATEGORICAL_COLUMNS = ["Gender", "Education Level", "Job Title"]
NUMERIC_COLUMNS = ["Age", "Years of Experience"]


@st.cache_resource
def load_artifacts():
    missing = [path.name for path in ARTIFACTS.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required model file(s): " + ", ".join(missing))
    return (
        joblib.load(ARTIFACTS["model"]),
        joblib.load(ARTIFACTS["encoder"]),
        joblib.load(ARTIFACTS["scaler"]),
    )


def category_options(encoder, index, fallback):
    categories = getattr(encoder, "categories_", None)
    try:
        values = [str(value) for value in categories[index].tolist() if pd.notna(value)]
        return values or fallback
    except (AttributeError, IndexError, TypeError):
        return fallback


def validate_feature_shapes(encoder, scaler, model, categorical, numeric, encoded):
    if categorical.shape != (1, len(CATEGORICAL_COLUMNS)):
        raise ValueError("The categorical inputs have an unexpected shape.")
    if numeric.shape != (1, len(NUMERIC_COLUMNS)):
        raise ValueError("The numeric inputs have an unexpected shape.")
    expected_categories = getattr(encoder, "n_features_in_", len(CATEGORICAL_COLUMNS))
    if expected_categories != categorical.shape[1]:
        raise ValueError("The encoder expects a different number of categorical features.")
    combined = np.concatenate([numeric, encoded], axis=1)
    expected_scaler = getattr(scaler, "n_features_in_", combined.shape[1])
    expected_model = getattr(model, "n_features_in_", expected_scaler)
    if combined.shape[1] != expected_scaler or expected_scaler != expected_model:
        raise ValueError(
            f"Feature mismatch: preprocessing produced {combined.shape[1]} features, "
            f"while the saved artifacts expect scaler={expected_scaler} and model={expected_model}."
        )
    return combined


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700&display=swap');
    :root { --ink:#1C1917; --espresso:#4A2511; --cream:#F7F5F2; --sand:#EAE4DC; --taupe:#DDD4C8; --panel:#DDD4C8; --border:#C8BCAE; --input:#26211E; --muted:#514942; }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background:var(--sand) !important; color:var(--ink); font-family:Inter, 'Plus Jakarta Sans', system-ui, sans-serif; }
    [data-testid="stHeader"] { background:transparent; }
    .block-container { max-width:820px; padding-top:3rem; padding-bottom:2rem; }
    h1,h2,h3 { font-family:'Plus Jakarta Sans',Inter,system-ui,sans-serif !important; color:var(--ink); font-weight:700 !important; }
    .subtitle { color:var(--muted); margin-top:-.6rem; margin-bottom:2rem; }
    div[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stForm"] { background:var(--panel) !important; border:1px solid var(--border); border-radius:14px; padding:1.2rem 1.4rem; }
    [data-testid="stExpander"], [data-testid="stExpander"] details, [data-testid="stExpander"] summary { background:var(--panel) !important; border:1px solid var(--border); border-radius:14px; color:var(--ink) !important; }
    [data-testid="stNumberInput"] input, [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div > div,
    [data-baseweb="input"], [data-baseweb="input"] input,
    [data-baseweb="select"] > div { background:#2B2420 !important; border-color:#514942 !important; border-radius:10px; color:#F7F5F2 !important; }
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div > div {
        background:#2B2420 !important; border:1px solid #514942 !important;
    }
    [data-testid="stNumberInput"] input, [data-testid="stSelectbox"] *,
    [data-baseweb="input"] input, [data-baseweb="select"] * { color:#F7F5F2 !important; }
    [data-testid="stNumberInput"] button, [data-testid="stNumberInput"] button *,
    [data-testid="stNumberInput"] [role="button"], [data-testid="stNumberInput"] [role="button"] * { background:#2B2420 !important; color:#F7F5F2 !important; fill:#F7F5F2 !important; }
    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p, label { color:var(--ink) !important; opacity:1 !important; font-weight:700 !important; }
    [data-testid="stMarkdownContainer"] p, [data-testid="stCaptionContainer"] { color:var(--ink); }
    [data-baseweb="popover"] [role="listbox"], [data-baseweb="popover"] [role="option"],
    [data-baseweb="popover"] [role="option"] *, [role="listbox"], [role="option"] {
        background:#2B2420 !important; color:#F7F5F2 !important; opacity:1 !important;
    }
    [data-baseweb="popover"] [aria-selected="true"], [role="option"][aria-selected="true"] {
        background:#4A2511 !important; color:#F7F5F2 !important;
    }
    div.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] button,
    button[kind="primaryFormSubmit"], button[type="submit"] { width:100%; min-height:3.2rem; background:#4A2511 !important; border:1px solid #3A1D0D !important; color:#F7F5F2 !important; border-radius:10px; font-weight:600; }
    div.stButton > button[kind="primary"] *, [data-testid="stFormSubmitButton"] button *,
    button[kind="primaryFormSubmit"] *, button[type="submit"] * { color:#F7F5F2 !important; }
    div.stButton > button[kind="primary"]:hover { background:#63351D; border-color:#63351D; }
    .result-card { background:var(--sand); border:1px solid var(--taupe); border-radius:16px; padding:1.5rem; margin-top:1rem; }
    .result-label { color:var(--muted); font-size:.92rem; }
    .result-value { color:var(--espresso); font-family:'Plus Jakarta Sans',Inter,system-ui,sans-serif; font-size:clamp(2rem,6vw,3.15rem); font-weight:700; font-variant-numeric:tabular-nums; letter-spacing:-.04em; }
    div[data-testid="stAlert"] { border-radius:10px; }
    @media (prefers-color-scheme: dark) { .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background:var(--cream); color:var(--ink); } }
    footer { visibility:hidden; }
    div[data-testid="stSelectbox"] > div > div,
    div[data-testid="stSelectbox"] div[data-baseweb="select"],
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div > div {
    background-color: #2B2420 !important;
    background: #2B2420 !important;
    border-color: #514942 !important;
}
div[data-testid="stAlert"],
div[data-testid="stAlert"] > div,
div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span {
    background-color: #243B2E !important;
    color: #F4F7F5 !important;
    border-color: #3E634E !important;
}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Employee Salary Predictor")
st.markdown('<p class="subtitle">Estimate annual compensation from employee experience and role details.</p>', unsafe_allow_html=True)
st.header("Enter Employee Information")

try:
    model, encoder, scaler = load_artifacts()
except FileNotFoundError as exc:
    st.error(f"The predictor is not ready. {exc}. Place all three files beside app.py and restart the app.")
    st.stop()
except Exception as exc:
    st.error(f"The saved model files could not be loaded ({exc.__class__.__name__}). Check that they match the installed scikit-learn version.")
    st.stop()

fallbacks = [
    ["Female", "Male", "Other"],
    ["Bachelor's", "Master's", "PhD", "High School"],
    ["Software Engineer", "Data Scientist", "Manager", "Analyst"],
]
options = [category_options(encoder, i, fallbacks[i]) for i in range(3)]

with st.container(border=True):
    left, right = st.columns(2, gap="large")
    with left:
        age = st.number_input("Age", min_value=18, max_value=100, value=30, step=1)
        gender = st.selectbox("Gender", options[0])
        education = st.selectbox("Education Level", options[1])
    with right:
        experience = st.number_input("Years of Experience", min_value=0.0, max_value=80.0, value=5.0, step=0.5)
        job_title = st.selectbox("Job Title", options[2])

    predict = st.button("Predict Salary", type="primary")

if predict:
    categorical = pd.DataFrame([[gender, education, job_title]], columns=CATEGORICAL_COLUMNS)
    numeric = np.asarray([[age, experience]], dtype=float)
    try:
        encoded = np.asarray(encoder.transform(categorical))
        if encoded.ndim != 2 or encoded.shape[0] != 1:
            raise ValueError("The encoder returned an unexpected feature shape.")
        combined = validate_feature_shapes(encoder, scaler, model, categorical, numeric, encoded)
        scaled = np.asarray(scaler.transform(combined))
        if scaled.ndim != 2 or scaled.shape[0] != 1:
            raise ValueError("The scaler returned an unexpected feature shape.")
        prediction = np.asarray(model.predict(scaled)).reshape(-1)
        if prediction.size != 1 or not np.isfinite(prediction[0]):
            raise ValueError("The model did not return one finite salary estimate.")
        salary = float(prediction[0])
        st.success("Prediction Complete!")
        st.markdown(
            f'<div class="result-card"><div class="result-label">Estimated Annual Salary</div>'
            f'<div class="result-value">${salary:,.0f}</div></div>',
            unsafe_allow_html=True,
        )
    except Exception as exc:
        st.error(f"Unable to predict with these inputs: {exc}. Verify that the encoder, scaler, and model were saved from the same training workflow.")

with st.expander("Model evaluation context"):
    st.caption("Approximate evaluation metrics: R² 0.78 and MAE $18,929. Salary outliers were reviewed using the interquartile range (IQR) method.")
