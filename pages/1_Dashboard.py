from datetime import datetime, timezone

import plotly.graph_objects as go
import streamlit as st

from components.ui import metric_card, page_header
from services.predictor import get_predictor
from utils.validation import validate_message


page_header("Dashboard", "Monitor message classification activity.")

repository = st.session_state.history_repository
summary = repository.summary()

columns = st.columns(4)
with columns[0]:
    metric_card("Analyzed", str(summary["total"]))
with columns[1]:
    metric_card("Spam", str(summary["spam"]))
with columns[2]:
    metric_card("Not Spam", str(summary["not_spam"]))
with columns[3]:
    metric_card("Spam rate", f"{summary['spam_share']:.1%}")

left, right = st.columns([1, 1])
with left:
    st.subheader("Classification distribution")
    if summary["total"]:
        fig = go.Figure(
            data=[
                go.Pie(
                    labels=["Spam", "Not Spam"],
                    values=[summary["spam"], summary["not_spam"]],
                    hole=0.68,
                    marker={"colors": ["#ef4444", "#22c55e"]},
                    textinfo="label+percent",
                )
            ]
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#172033",
            plot_bgcolor="#172033",
            margin={"l": 20, "r": 20, "t": 20, "b": 20},
            showlegend=False,
        )
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("No classification activity yet.")

with right:
    st.subheader("Recent activity")
    records = repository.list_records()[:5]
    if records:
        st.dataframe(
            [
                {
                    "Timestamp": record["created_at"],
                    "Message": record["message_preview"],
                    "Prediction": record["predicted_label"],
                    "Source": record["source"],
                }
                for record in records
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Run a single or bulk analysis to populate recent activity.")

st.subheader("Quick message analysis")
with st.form("dashboard_quick_analysis", border=True):
    message = st.text_area("Message", height=120, placeholder="Paste a message here...")
    submitted = st.form_submit_button("Analyze message", type="primary", icon=":material/search:")

if submitted:
    error = validate_message(message)
    if error:
        st.warning(error)
    else:
        predictor = get_predictor()
        try:
            result = predictor.predict_one(message)
            repository.add(
                datetime.now(timezone.utc).isoformat(),
                message.strip().replace("\n", " ")[:160],
                result.label,
                result.probability,
                "single",
                predictor.model_version,
            )
            if result.label == "Spam":
                st.error(f"Spam — spam probability: {result.probability:.1%}" if result.probability is not None else "Spam")
            else:
                st.success(f"Not Spam — spam probability: {result.probability:.1%}" if result.probability is not None else "Not Spam")
        except RuntimeError as exc:
            st.error(str(exc))
