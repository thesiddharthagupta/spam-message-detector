from pathlib import Path

import streamlit as st

from database.history_repository import HistoryRepository
from database.schema import initialize_database
from services.predictor import get_predictor


ROOT = Path(__file__).resolve().parent
DATABASE_PATH = ROOT / "data" / "spam_detection.db"
initialize_database(DATABASE_PATH)

st.set_page_config(
    page_title="SpamGuard AI",
    page_icon=":material/shield:",
    layout="wide",
)

predictor = get_predictor()
try:
    predictor.load()
    model_status = "READY"
except RuntimeError:
    model_status = "UNAVAILABLE"

pages = [
    st.Page("pages/1_Dashboard.py", title="Dashboard", icon=":material/dashboard:"),
    st.Page("pages/2_Single_Detection.py", title="Single Detection", icon=":material/mark_email_unread:"),
    st.Page("pages/3_Bulk_Detection.py", title="Bulk Detection", icon=":material/upload_file:"),
    st.Page("pages/4_Analytics.py", title="Analytics", icon=":material/analytics:"),
    st.Page("pages/5_History.py", title="History", icon=":material/history:"),
    st.Page("pages/6_About_Model.py", title="About Model", icon=":material/info:"),
]

st.logo(str(ROOT / "assets" / "logo.svg"), size="large")
navigation = st.navigation(pages)

with st.sidebar:
    st.caption("Model system")
    if model_status == "READY":
        st.badge("Ready", icon=":material/check_circle:", color="green")
    else:
        st.badge("Unavailable", icon=":material/error:", color="red")

st.session_state.setdefault("database_path", DATABASE_PATH)
st.session_state.setdefault("history_repository", HistoryRepository(DATABASE_PATH))

navigation.run()
