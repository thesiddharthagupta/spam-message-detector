from datetime import date, timedelta

import plotly.graph_objects as go
import streamlit as st

from components.ui import page_header


page_header("Analytics", "Usage insights from locally stored prediction history.")

date_option = st.segmented_control(
    "Date range",
    options=["Last 7 days", "Last 30 days", "All time"],
    default="All time",
)
days = None
if date_option == "Last 7 days":
    days = 7
elif date_option == "Last 30 days":
    days = 30
start_date = (date.today() - timedelta(days=days)).isoformat() if days else None

records = st.session_state.history_repository.list_records(start_date=start_date)
if not records:
    st.info("No prediction data exists for this date range.")
else:
    left, right = st.columns(2)
    spam_count = sum(record["predicted_label"] == "Spam" for record in records)
    not_spam_count = sum(record["predicted_label"] == "Not Spam" for record in records)

    with left:
        st.subheader("Spam vs Not Spam")
        fig = go.Figure(
            go.Bar(
                x=["Spam", "Not Spam"],
                y=[spam_count, not_spam_count],
                marker={"color": ["#ef4444", "#22c55e"]},
            )
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#172033",
            plot_bgcolor="#172033",
            margin={"l": 40, "r": 20, "t": 20, "b": 40},
        )
        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("Messages over time")
        counts = {}
        for record in records:
            day = record["created_at"][:10]
            counts[day] = counts.get(day, 0) + 1
        fig = go.Figure(
            go.Scatter(
                x=list(sorted(counts)),
                y=[counts[key] for key in sorted(counts)],
                mode="lines+markers",
                line={"color": "#8b5cf6"},
            )
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#172033",
            plot_bgcolor="#172033",
            margin={"l": 40, "r": 20, "t": 20, "b": 40},
        )
        st.plotly_chart(fig, width="stretch")

st.subheader("Offline model evaluation")
st.info(
    "Verified labeled evaluation data is unavailable in this project. "
    "Accuracy, precision, recall, F1, and a confusion matrix are not displayed."
)
