import streamlit as st
import pandas as pd
import numpy as np
import joblib, os
from datetime import timedelta


# Paths
import pathlib
BASE_DIR       = str(pathlib.Path(__file__).parent.parent)
DATA_PATH_SIM  = os.path.join(BASE_DIR, "Data", "Input", "Final_Dataset_simulated.xlsx")
XGB_MODEL_PATH = os.path.join(BASE_DIR, "Data", "Output", "Final_model", "Final_model_xgboost.pkl")
RF_MODEL_PATH  = os.path.join(BASE_DIR, "Data", "Output", "Final_model", "model_random_forest.pkl")
UPLOAD_LOG     = os.path.join(BASE_DIR, "Data", "Input",  "upload_log.json")

# Credentials & risk thresholds
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "dengue@2025"

RISK_LOW    = 20
RISK_MEDIUM = 75

# Helper functions
def check_login(u, p):
    return u == ADMIN_USERNAME and p == ADMIN_PASSWORD

def risk_label(cases):
    if cases < RISK_LOW:
        return "Low"
    elif cases < RISK_MEDIUM:
        return "Medium"
    else:
        return "High"

def risk_color(label):
    return {"Low": "#2563EB", "Medium": "#D9B04D", "High": "#D15E5E"}.get(label, "#888")

def risk_badge(label):
    c = risk_color(label)
    return f'<span style="background:{c};color:white;padding:3px 12px;border-radius:12px;font-size:12px;font-weight:700;letter-spacing:0.3px">{label}</span>'


# Themes & CSS injection
def inject_css(dark=True):
    if dark:
        BG         = "#0B0C10"
        CARD_BG    = "#161B22"
        CARD_BOR   = "#2D333B"
        TEXT_PRI   = "#E2E8F0"
        TEXT_SEC   = "#6E7681"
        PLOT_BG    = "#161B22"
        PAPER_BG   = "#0B0C10"
        GRID_COL   = "#2D333B"
        SECT_BOR   = "#2D333B"
        ALERT_BG   = "#0A1714"
        ALERT_BOR  = "#1B2F2A"
        ALERT_COL  = "#2563EB"
        WARN_BG    = "#1A1010"
        WARN_BOR   = "#2B1616"
        WARN_COL   = "#F87171"
    else:
        BG         = "#F4F7FC"
        CARD_BG    = "#FFFFFF"
        CARD_BOR   = "#E2E8F5"
        TEXT_PRI   = "#0B1E3D"
        TEXT_SEC   = "#5A6A8A"
        PLOT_BG    = "white"
        PAPER_BG   = "white"
        GRID_COL   = "#F0F4FA"
        SECT_BOR   = "#E2E8F5"
        ALERT_BG   = "#EFF6FF"
        ALERT_BOR  = "#BFDBFE"
        ALERT_COL  = "#1E40AF"
        WARN_BG    = "#FEF2F2"
        WARN_BOR   = "#FECACA"
        WARN_COL   = "#991B1B"


    st.session_state.theme = {
        "BG": BG, "CARD_BG": CARD_BG, "CARD_BOR": CARD_BOR, "TEXT_PRI": TEXT_PRI, "TEXT_SEC": TEXT_SEC,
        "PLOT_BG": PLOT_BG, "PAPER_BG": PAPER_BG, "GRID_COL": GRID_COL, "SECT_BOR": SECT_BOR,
        "ALERT_BG": ALERT_BG, "ALERT_BOR": ALERT_BOR, "ALERT_COL": ALERT_COL,
        "WARN_BG": WARN_BG, "WARN_BOR": WARN_BOR, "WARN_COL": WARN_COL, "DARK": dark
    }

    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"], .stApp {{
        font-family: 'Inter', sans-serif;
        background-color: {BG} !important;
        color: {TEXT_PRI} !important;
    }}

    /* Sidebar */
    [data-testid="stSidebar"] {{
        background: {"#0B0C10" if dark else "linear-gradient(180deg,#0B1E3D 0%,#1a3a6b 100%)"} !important;
        border-right: 1px solid {"#2D333B" if dark else "#1a3a6b"};
    }}
    [data-testid="stSidebar"] * {{ color: {"#E2E8F0" if dark else "#E8EEF7"} !important; }}
    [data-testid="stSidebar"] .stButton > button {{
        background: rgba(255,255,255,0.12) !important;
        color: #E8EEF7 !important;
        border: 1px solid rgba(255,255,255,0.2) !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        width: 100%;
        transition: background 0.2s !important;
    }}
    [data-testid="stSidebar"] .stButton > button:hover {{
        background: rgba(255,255,255,0.22) !important;
        color: white !important;
    }}
    
    /* Native navigation styling */
    [data-testid="stSidebarNav"] {{ width: 100% !important; }}
    
    /* Page background */
    .main .block-container {{
        background: {BG} !important;
        padding-top: 24px;
    }}

    /* Metric cards */
    .metric-card {{
        background: {CARD_BG};
        border-radius: 14px;
        padding: 22px 26px;
        border: 1px solid {CARD_BOR};
        border-top: 3px solid {"#2563EB" if dark else "#2563EB"};
        box-shadow: 0 4px 12px rgba(0,0,0,{"0.4" if dark else "0.06"});
        margin-bottom: 12px;
        transition: transform 0.15s;
    }}
    .metric-card:hover {{ transform: translateY(-2px); }}
    .metric-card .value {{
        font-size: 34px; font-weight: 800; color: {"#E2E8F0" if dark else "#1a3a6b"};
        font-family: 'JetBrains Mono', monospace; letter-spacing: -1px;
    }}
    .metric-card .label {{
        font-size: 11px; color: {TEXT_SEC}; margin-top: 6px;
        text-transform: uppercase; letter-spacing: 1px; font-weight: 600;
    }}
    .metric-card .sublabel {{
        font-size: 12px; color: {TEXT_SEC}; margin-top: 2px;
    }}

    /* District cards */
    .district-card {{
        background: {CARD_BG};
        border-radius: 12px;
        padding: 14px 20px;
        margin: 6px 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
        border: 1px solid {CARD_BOR};
        border-left: 4px solid {"#D15E5E" if dark else "#E74C3C"};
        box-shadow: 0 1px 6px rgba(0,0,0,{"0.3" if dark else "0.04"});
        transition: transform 0.15s;
    }}
    .district-card:hover {{ transform: translateX(3px); }}

    /* Section headers */
    .section-header {{
        font-size: 17px;
        font-weight: 700;
        color: {TEXT_PRI};
        margin: 20px 0 12px 0;
        padding-bottom: 8px;
        border-bottom: 2px solid {SECT_BOR};
        display: flex;
        align-items: center;
        gap: 8px;
    }}

    /* Page title */
    .page-title {{
        font-size: 30px;
        font-weight: 800;
        color: {TEXT_PRI};
        margin-bottom: 4px;
        letter-spacing: -0.5px;
    }}
    .page-subtitle {{
        font-size: 14px;
        color: {TEXT_SEC};
        margin-bottom: 24px;
        font-weight: 400;
    }}

    /* Alerts */
    .alert-info {{
        background: {ALERT_BG};
        border: 1px solid {ALERT_BOR};
        border-radius: 10px;
        padding: 12px 16px;
        color: {ALERT_COL};
        font-size: 13px;
        font-weight: 500;
    }}
    .alert-high {{
        background: {WARN_BG};
        border: 1px solid {WARN_BOR};
        border-radius: 10px;
        padding: 12px 16px;
        color: {WARN_COL};
        font-size: 13px;
        font-weight: 500;
    }}

    /* Admin badge */
    .admin-badge {{
        display: inline-block;
        background: {"#2A1800" if dark else "#FFF7ED"};
        border: 1px solid {"#7A3800" if dark else "#FED7AA"};
        border-radius: 6px;
        padding: 4px 12px;
        color: {"#FFA040" if dark else "#C2410C"};
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.5px;
    }}

    /* Stat explainer box */
    .stat-explain {{
        background: {CARD_BG};
        border: 1px solid {CARD_BOR};
        border-radius: 12px;
        padding: 16px 20px;
        margin: 8px 0;
        font-size: 13px;
        color: {TEXT_PRI};
        line-height: 1.6;
    }}
    .stat-explain .stat-title {{
        font-size: 14px;
        font-weight: 700;
        color: {"#7AABF0" if dark else "#1a3a6b"};
        margin-bottom: 6px;
    }}
    .stat-explain .stat-score {{
        font-size: 28px;
        font-weight: 800;
        font-family: 'JetBrains Mono', monospace;
        color: {"#7AABF0" if dark else "#1a3a6b"};
    }}

    /* Streamlit native buttons */
    .stButton > button {{
        background: #1a3a6b !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        transition: background 0.2s !important;
    }}
    .stButton > button:hover {{
        background: #2563EB !important;
        color: white !important;
    }}
    .stDownloadButton > button {{
        background: #1a3a6b !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }}
    .stDownloadButton > button:hover {{
        background: #2563EB !important;
        color: white !important;
    }}
    .stFormSubmitButton > button {{
        background: #1a3a6b !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }}
    .stFormSubmitButton > button:hover {{
        background: #2563EB !important;
    }}
    /* Hide the form input instruction text that overlaps with password icons */
    [data-testid="InputInstructions"] {{ display: none !important; }}
    #MainMenu {{visibility: hidden;}} footer {{visibility: hidden;}}
    </style>
    """, unsafe_allow_html=True)



# Data & model loaders
@st.cache_data(ttl=300)
def load_data():
    data_path = DATA_PATH_SIM
    df = pd.read_excel(data_path)
    df['WeekStart'] = pd.to_datetime(df['WeekStart'])
    df['WeekEnd']   = pd.to_datetime(df['WeekEnd'])

    latest_week     = df['WeekStart'].max()
    latest_week_end = df.loc[df['WeekStart'] == latest_week, 'WeekEnd'].max()

    st.session_state['_data_source'] = os.path.basename(data_path)
    return df, latest_week, latest_week_end

@st.cache_resource
def load_models():
    return joblib.load(XGB_MODEL_PATH), joblib.load(RF_MODEL_PATH)

def get_feature_cols(df):
    return [c for c in df.columns if c not in ['WeekStart', 'WeekEnd', 'District', 'Target_NextWeek']]

# Prediction helper: generates next-week forecast for all districts
def predict_next_week(df, model):
    latest_week = df['WeekStart'].max()
    latest = (
        df[df['WeekStart'] == latest_week]
        .sort_values('WeeklyCases', ascending=False)
        .drop_duplicates(subset='District')
        .copy()
    )

    feat_cols = get_feature_cols(df)
    preds = np.clip(model.predict(latest[feat_cols]), 0, None)
    latest['PredictedCases'] = np.round(preds).astype(int)
    latest['RiskLevel'] = latest['PredictedCases'].apply(risk_label)

    next_start = latest['WeekEnd'].iloc[0] + timedelta(days=1)
    latest['PredWeekStart'] = next_start
    latest['PredWeekEnd'] = next_start + timedelta(days=6)

    return latest[['District', 'latitude', 'longitude', 'WeekStart',
                   'PredWeekStart', 'PredWeekEnd', 'WeeklyCases',
                   'PredictedCases', 'RiskLevel']].sort_values('PredictedCases', ascending=False)

# Plotly figure theme configuration
def plot_cfg(fig, h=380):
    t = st.session_state.theme
    fig.update_layout(
        height=h,
        plot_bgcolor=t['PLOT_BG'],
        paper_bgcolor=t['PAPER_BG'],
        font=dict(family="Inter", color=t['TEXT_PRI']),
        margin=dict(t=40, b=40, l=10, r=10)
    )
    fig.update_xaxes(showgrid=True, gridcolor=t['GRID_COL'], color=t['TEXT_SEC'])
    fig.update_yaxes(showgrid=True, gridcolor=t['GRID_COL'], color=t['TEXT_SEC'])
    return fig
