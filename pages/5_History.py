import pandas as pd
import streamlit as st

from components.ui import page_header
from utils.export import dataframe_to_csv


page_header("Detection History", "Search, review, and export locally stored predictions.")

search_column, label_column, date_column = st.columns([2, 1, 1])
with search_column:
    search = st.text_input("Search message preview")
with label_column:
    label = st.selectbox("Prediction", ["All", "Spam", "Not Spam"])
with date_column:
    date_value = st.date_input("From date", value=None)

start_date = date_value.isoformat() if date_value else None
records = st.session_state.history_repository.list_records(
    search=search,
    label=label,
    start_date=start_date,
)

if not records:
    st.info("No history records match the current filters.")
else:
    display = pd.DataFrame(
        [
            {
                "Timestamp": record["created_at"],
                "Message preview": record["message_preview"],
                "Prediction": record["predicted_label"],
                "Spam probability": (
                    f"{record['probability']:.1%}"
                    if record["probability"] is not None
                    else "—"
                ),
                "Source": record["source"],
                "Model": record["model_version"],
            }
            for record in records
        ]
    )
    st.dataframe(display, width="stretch", hide_index=True)

    export_column, clear_column = st.columns(2)
    with export_column:
        st.download_button(
            "Export history CSV",
            data=dataframe_to_csv(display),
            file_name="spam_detection_history.csv",
            mime="text/csv",
            icon=":material/download:",
        )
    with clear_column:
        if st.button("Clear all history", icon=":material/delete_forever:", type="secondary"):
            st.session_state.confirm_clear_history = True

if st.session_state.get("confirm_clear_history"):
    st.warning("Clear every saved prediction record?")
    confirm, cancel = st.columns(2)
    if confirm.button("Yes, clear history", type="primary"):
        st.session_state.history_repository.clear()
        st.session_state.confirm_clear_history = False
        st.success("Detection history cleared.")
        st.rerun()
    if cancel.button("Cancel"):
        st.session_state.confirm_clear_history = False
        st.rerun()
