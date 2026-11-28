from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from components.ui import page_header
from services.predictor import get_predictor
from utils.export import dataframe_to_csv
from utils.validation import preview_csv


page_header("Bulk Detection", "Upload a CSV, choose a text column, and classify each message.")

uploaded = st.file_uploader("CSV file", type=["csv"])
if uploaded is None:
    st.info("Upload a UTF-8 CSV file no larger than 5 MB.")
else:
    data, error = preview_csv(uploaded)
    if error:
        st.error(error)
    else:
        st.caption(
            f"File: {uploaded.name}  •  {len(data):,} rows  •  "
            f"{len(data.columns):,} columns  •  {uploaded.size:,} bytes"
        )
        st.subheader("Preview")
        st.dataframe(data.head(10), width="stretch", hide_index=True)

        text_column = st.selectbox("Message text column", options=list(data.columns))
        run = st.button("Run batch analysis", type="primary", icon=":material/play_arrow:")

        if run:
            series = data[text_column]
            valid_mask = series.notna() & series.astype(str).str.strip().ne("")
            valid_texts = series.loc[valid_mask].astype(str).tolist()
            skipped = int((~valid_mask).sum())

            if not valid_texts:
                st.warning("No valid messages were found in the selected column.")
            else:
                predictor = get_predictor()
                try:
                    with st.spinner(f"Analyzing {len(valid_texts):,} messages..."):
                        predictions = predictor.predict_many(valid_texts)

                    output = data.copy()
                    output["predicted_label"] = pd.Series(
                        index=data.index, dtype="object"
                    )
                    output["spam_probability"] = pd.Series(index=data.index, dtype="float")
                    valid_indexes = output.index[valid_mask]
                    output.loc[valid_indexes, "predicted_label"] = [
                        item.label for item in predictions
                    ]
                    output.loc[valid_indexes, "spam_probability"] = [
                        item.probability for item in predictions
                    ]

                    counts = output.loc[valid_indexes, "predicted_label"].value_counts()
                    spam_count = int(counts.get("Spam", 0))
                    not_spam_count = int(counts.get("Not Spam", 0))
                    columns = st.columns(4)
                    for column, label, value in zip(
                        columns,
                        ("Analyzed", "Spam", "Not Spam", "Skipped"),
                        (len(valid_texts), spam_count, not_spam_count, skipped),
                    ):
                        column.metric(label, value)

                    st.subheader("Batch results")
                    st.dataframe(output, width="stretch", hide_index=True)

                    csv_bytes = dataframe_to_csv(output)
                    st.download_button(
                        "Download classified CSV",
                        data=csv_bytes,
                        file_name="classified_predictions.csv",
                        mime="text/csv",
                        icon=":material/download:",
                    )

                    now = datetime.now(timezone.utc).isoformat()
                    st.session_state.history_repository.add_many(
                        {
                            "created_at": now,
                            "message_preview": str(text).replace("\n", " ")[:160],
                            "predicted_label": item.label,
                            "probability": item.probability,
                            "source": "bulk",
                            "model_version": predictor.model_version,
                        }
                        for text, item in zip(valid_texts, predictions)
                    )
                except RuntimeError as exc:
                    st.error(str(exc))
