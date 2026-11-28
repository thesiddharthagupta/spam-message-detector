from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Iterable


class HistoryRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def add(
        self,
        created_at: str,
        message_preview: str,
        predicted_label: str,
        probability: float | None,
        source: str,
        model_version: str,
    ) -> int:
        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            cursor = connection.execute(
                """
                INSERT INTO predictions
                (created_at, message_preview, predicted_label, probability, source, model_version)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (created_at, message_preview, predicted_label, probability, source, model_version),
            )
            return int(cursor.lastrowid)

    def add_many(self, records: Iterable[dict]) -> None:
        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            connection.executemany(
                """
                INSERT INTO predictions
                (created_at, message_preview, predicted_label, probability, source, model_version)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        record["created_at"],
                        record["message_preview"],
                        record["predicted_label"],
                        record["probability"],
                        record["source"],
                        record["model_version"],
                    )
                    for record in records
                ],
            )

    def list_records(
        self,
        search: str = "",
        label: str = "All",
        start_date: str | None = None,
    ) -> list[dict]:
        clauses = []
        parameters: list[str] = []
        if search:
            clauses.append("message_preview LIKE ?")
            parameters.append(f"%{search}%")
        if label != "All":
            clauses.append("predicted_label = ?")
            parameters.append(label)
        if start_date:
            clauses.append("substr(created_at, 1, 10) >= ?")
            parameters.append(start_date)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                f"""
                SELECT id, created_at, message_preview, predicted_label,
                       probability, source, model_version
                FROM predictions
                {where}
                ORDER BY created_at DESC, id DESC
                """,
                parameters,
            ).fetchall()
        return [dict(row) for row in rows]

    def summary(self) -> dict:
        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            row = connection.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN predicted_label = 'Spam' THEN 1 ELSE 0 END) AS spam,
                    SUM(CASE WHEN predicted_label = 'Not Spam' THEN 1 ELSE 0 END) AS not_spam
                FROM predictions
                """
            ).fetchone()
        total = int(row[0] or 0)
        spam = int(row[1] or 0)
        not_spam = int(row[2] or 0)
        return {
            "total": total,
            "spam": spam,
            "not_spam": not_spam,
            "spam_share": (spam / total) if total else 0.0,
        }

    def clear(self) -> None:
        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            connection.execute("DELETE FROM predictions")
