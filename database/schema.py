import sqlite3
from contextlib import closing
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    message_preview TEXT,
    predicted_label TEXT NOT NULL,
    probability REAL,
    source TEXT NOT NULL,
    model_version TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_created_at
ON predictions(created_at);

CREATE INDEX IF NOT EXISTS idx_predictions_label
ON predictions(predicted_label);
"""


def initialize_database(database_path: Path) -> None:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database_path)) as connection, connection:
        connection.executescript(SCHEMA)
