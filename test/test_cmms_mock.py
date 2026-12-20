from src.cmms_mock import emit_red_tier_work_orders


def test_emits_only_for_red_tier_one_per_engine():
    sent: list[dict] = []
    preds = [
        {"predicted_rul": 118.0, "risk_tier": "Green", "recommended_action": "Monitor"},
        {"predicted_rul": 72.0, "risk_tier": "Yellow", "recommended_action": "Plan inspection"},
        {"predicted_rul": 31.0, "risk_tier": "Red", "recommended_action": "Prioritize review"},
        {"predicted_rul": 19.0, "risk_tier": "Red", "recommended_action": "Prioritize review"},
    ]

    emitted = emit_red_tier_work_orders(
        predictions=preds,
        model_version="1.0.0",
        sender=sent.append,
        unit_numbers=[1, 2, 3, 4],
    )

    assert len(emitted) == 2
    assert len(sent) == 2
    assert [p["unit_number"] for p in sent] == [3, 4]
    assert all(p["advisory_only"] is True for p in sent)