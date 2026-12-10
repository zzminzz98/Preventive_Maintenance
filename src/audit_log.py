from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

DEFAULT_AUDIT_DB_PATH = Path("reports/prediction_audit.db")


def init_audit_db(db_path: Path = DEFAULT_AUDIT_DB_PATH) -> Path:
    """Create the non-PII prediction_audit_log table if it does not exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                model_version TEXT NOT NULL,
                predicted_rul REAL NOT NULL,
                risk_tier TEXT NOT NULL,
                top_features_json TEXT NOT NULL,
                warnings_count INTEGER NOT NULL
            )
            """
        )
        conn.commit()
    return db_path


def log_prediction_event(
    endpoint: str,
    model_version: str,
    predicted_rul: float,
    risk_tier: str,
    top_features: list[dict[str, Any]] | None = None,
    warnings: list[str] | None = None,
    db_path: Path = DEFAULT_AUDIT_DB_PATH,
) -> bool:
    """Append a single non-PII prediction audit event; return True if persisted."""
    try:
        init_audit_db(db_path)
        ts = datetime.now(timezone.utc).isoformat()
        features_payload = json.dumps(top_features or [])
        warn_count = len(warnings or [])

        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """
                INSERT INTO prediction_audit_log (
                    timestamp_utc,
                    endpoint,
                    model_version,
                    predicted_rul,
                    risk_tier,
                    top_features_json,
                    warnings_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    endpoint,
                    model_version,
                    float(predicted_rul),
                    risk_tier,
                    features_payload,
                    warn_count,
                ),
            )
            conn.commit()
        return True
    except Exception:
        return False