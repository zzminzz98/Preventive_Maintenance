import sqlite3

from src.audit_log import init_audit_db, log_prediction_event


def test_audit_log_persists_non_pii_record(tmp_path):
    db_file = tmp_path / "audit.db"
    init_audit_db(db_file)

    ok = log_prediction_event(
        endpoint="/predict",
        model_version="1.0.0",
        predicted_rul=42.5,
        risk_tier="Red",
        top_features=[{"feature": "sensor_11", "share_pct": 56.93}],
        warnings=["sensor_11 (48.5) is outside training range"],
        db_path=db_file,
    )
    assert ok is True

    with sqlite3.connect(db_file) as conn:
        rows = conn.execute(
            "SELECT endpoint, model_version, predicted_rul, risk_tier, warnings_count FROM prediction_audit_log"
        ).fetchall()

    assert len(rows) == 1
    assert rows[0] == ("/predict", "1.0.0", 42.5, "Red", 1)