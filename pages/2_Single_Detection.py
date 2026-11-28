from datetime import datetime, timezone

import streamlit as st

from components.ui import page_header
from services.predictor import get_predictor
from utils.validation import MAX_MESSAGE_LENGTH, validate_message


page_header("Single Detection", "Paste a message to classify it using the trained model.")


def clear_message() -> None:
    st.session_state["single_message"] = ""


message = st.text_area(
    "Message to check",
    height=180,
    max_chars=MAX_MESSAGE_LENGTH,
    placeholder="Enter or paste message text...",
    key="single_message",
)

st.caption(f"{len(message):,} / {MAX_MESSAGE_LENGTH:,} characters")
clear_column, analyze_column = st.columns(2, vertical_alignment="center")
clear_column.button(
    "Clear",
    icon=":material/delete:",
    on_click=clear_message,
    width="stretch",
)
analyze = analyze_column.button(
    "Analyze Message",
    type="primary",
    icon=":material/search:",
    width="stretch",
)

if analyze:
    error = validate_message(message)
    if error:
        st.warning(error)
    else:
        predictor = get_predictor()
        try:
            with st.spinner("Analyzing message..."):
                result = predictor.predict_one(message)
            with st.container(border=True):
                st.badge(
                    result.label,
                    icon=(
                        ":material/error:"
                        if result.label == "Spam"
                        else ":material/check_circle:"
                    ),
                    color="red" if result.label == "Spam" else "green",
                )
                if result.probability_available:
                    st.metric("Spam probability", f"{result.probability:.1%}")
                    st.caption("The model's estimated probability that the message is Spam; not a guarantee.")
                else:
                    st.caption("This model does not provide a supported probability.")

            st.session_state.history_repository.add(
                datetime.now(timezone.utc).isoformat(),
                message.strip().replace("\n", " ")[:160],
                result.label,
                result.probability,
                "single",
                predictor.model_version,
            )
        except RuntimeError as exc:
            st.error(str(exc))
