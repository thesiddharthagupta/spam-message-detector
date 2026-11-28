import io

import pandas as pd

MAX_MESSAGE_LENGTH = 5000
MAX_CSV_BYTES = 5 * 1024 * 1024
MAX_CSV_ROWS = 50_000


def validate_message(text: str) -> str | None:
    if not text or not text.strip():
        return "Enter a message before analysis."
    if len(text) > MAX_MESSAGE_LENGTH:
        return f"Message exceeds the {MAX_MESSAGE_LENGTH:,}-character limit."
    return None


def preview_csv(uploaded_file) -> tuple[pd.DataFrame, str | None]:
    if uploaded_file.size > MAX_CSV_BYTES:
        return pd.DataFrame(), "CSV exceeds the 5 MB upload limit."
    try:
        content = uploaded_file.getvalue()
        data = pd.read_csv(io.BytesIO(content))
    except UnicodeDecodeError:
        return pd.DataFrame(), "Could not read the file. Export it as UTF-8 CSV and retry."
    except Exception:
        return pd.DataFrame(), "Could not parse the CSV. Check the file format and try again."

    if len(data) > MAX_CSV_ROWS:
        return pd.DataFrame(), f"CSV exceeds the {MAX_CSV_ROWS:,}-row limit."
    if data.empty:
        return data, "The CSV has no data rows."
    return data, None
