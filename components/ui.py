from __future__ import annotations

import streamlit as st


def page_header(title: str, description: str) -> None:
    st.title(title)
    st.caption(description)


def metric_card(label: str, value: str) -> None:
    st.metric(label, value, border=True, height="stretch")


def status_badge(label: str, status: str = "neutral") -> None:
    colors = {"safe": "green", "spam": "red", "neutral": "blue"}
    icons = {
        "safe": ":material/check_circle:",
        "spam": ":material/error:",
        "neutral": ":material/info:",
    }
    st.badge(
        label,
        icon=icons.get(status, icons["neutral"]),
        color=colors.get(status, "blue"),
    )
