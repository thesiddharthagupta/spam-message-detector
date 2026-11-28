# Link & spam checker
A dark, local Streamlit application for spam-message demonstration and analysis.
The app includes single and bulk CSV detection, SQLite-backed history, usage
analytics, and model information.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The message classifier is a small scikit-learn model trained from illustrative
examples bundled with the app. It does not call an external AI service and is
not a production spam detector. No external model artifact is currently
included.

Predictions are stored locally in `data/spam_detection.db`. History stores a
160-character message preview, prediction, optional probability, source, model
version, and timestamp. Use the History page to export or clear records.

## Run tests

```powershell
python -m unittest discover -s tests
```
