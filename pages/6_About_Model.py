import streamlit as st

from components.ui import page_header, status_badge
from services.predictor import get_predictor


page_header("About the Model", "Verified model details and runtime status.")

predictor = get_predictor()
try:
    predictor.load()
    status = "Loaded"
    status_type = "safe"
except RuntimeError:
    status = "Unavailable"
    status_type = "spam"

left, right = st.columns(2)
with left:
    st.subheader("Model information")
    st.markdown(
        f"**Model name:** Bundled illustrative TF-IDF classifier  \n"
        f"**Algorithm:** Logistic regression  \n"
        f"**Vectorizer:** Fitted TF-IDF  \n"
        f"**Preprocessing:** TfidfVectorizer with unigram/bigram features  \n"
        f"**Classes:** 0 = Not Spam, 1 = Spam  \n"
        f"**Model version:** `{predictor.model_version}`"
    )
with right:
    st.subheader("Runtime status")
    status_badge(status, status_type)
    st.caption("The app is using a small bundled demonstration model.")

st.subheader("Evaluation status")
st.info(
    "No verified evaluation report or labeled test set is included. "
    "Accuracy, precision, recall, F1, and confusion matrix are unavailable."
)

st.subheader("Important limitations")
st.caption(
    "This demonstration model is trained from illustrative examples bundled with "
    "the application. It is not a replacement for a production spam filter."
)
