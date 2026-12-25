from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    project_root: Path = ROOT
    frontend_origin: str = os.getenv("FRONTEND_ORIGIN", "http://localhost:5173")
    history_path: Path = Path(os.getenv("PREDICTIVE_MAINTENANCE_HISTORY_DB", ROOT / "backend/data/history.sqlite3"))
    max_csv_bytes: int = 1_000_000
    max_csv_rows: int = 10_000
    max_request_body_bytes: int = 1_100_000
    mc_passes: int = 50


settings = Settings()
