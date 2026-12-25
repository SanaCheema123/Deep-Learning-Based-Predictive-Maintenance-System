from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


class HistoryStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS predictions (
                prediction_id TEXT PRIMARY KEY,
                timestamp_utc TEXT NOT NULL,
                dataset TEXT NOT NULL,
                model TEXT NOT NULL,
                predicted_rul REAL NOT NULL,
                uncertainty_json TEXT,
                input_metadata_json TEXT NOT NULL
            )""")

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def add(self, dataset: str, model: str, predicted_rul: float,
            input_metadata: dict, uncertainty: dict | None = None) -> dict:
        prediction_id = str(uuid4())
        timestamp = datetime.now(timezone.utc).isoformat()
        with self._connect() as db:
            db.execute("INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?, ?)",
                       (prediction_id, timestamp, dataset, model, float(predicted_rul),
                        json.dumps(uncertainty, allow_nan=False) if uncertainty is not None else None,
                        json.dumps(input_metadata, allow_nan=False)))
        return {"prediction_id": prediction_id, "timestamp_utc": timestamp, "dataset": dataset,
                "model": model, "predicted_rul": float(predicted_rul), "uncertainty": uncertainty,
                "input_metadata": input_metadata}

    @staticmethod
    def _decode(row):
        if row is None:
            return None
        return {"prediction_id": row["prediction_id"], "timestamp_utc": row["timestamp_utc"],
                "dataset": row["dataset"], "model": row["model"], "predicted_rul": float(row["predicted_rul"]),
                "uncertainty": json.loads(row["uncertainty_json"]) if row["uncertainty_json"] else None,
                "input_metadata": json.loads(row["input_metadata_json"])}

    def list(self, limit: int = 100, offset: int = 0) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM predictions ORDER BY timestamp_utc DESC LIMIT ? OFFSET ?",
                              (limit, offset)).fetchall()
        return [self._decode(row) for row in rows]

    def get(self, prediction_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM predictions WHERE prediction_id=?", (prediction_id,)).fetchone()
        return self._decode(row)

    def delete(self, prediction_id: str) -> bool:
        with self._connect() as db:
            cur = db.execute("DELETE FROM predictions WHERE prediction_id=?", (prediction_id,))
        return cur.rowcount == 1
