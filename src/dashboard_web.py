import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st

DEFAULT_API_URL = os.getenv("RUL_API_URL", "http://127.0.0.1:8000")
DEFAULT_TEST_PATH = Path("CMAPSSData/test_FD001.txt")
DEFAULT_METADATA_PATH = Path("models/model_metadata.json")

CMAPSS_COLUMNS = (
    ["unit_number", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

TIER_SORT_ORDER = {"Red": 0, "Yellow": 1, "Green": 2}


def extract_latest_engine_rows(
    test_path: Path = DEFAULT_TEST_PATH,
    feature_names: list[str] | None = None,
) -> pd.DataFrame:
    """Load FD001 test data and return one row (latest cycle) per engine."""
    if not test_path.exists():
        raise FileNotFoundError(f"Test dataset not found: {test_path}")

    df = pd.read_csv(test_path, sep=r"\s+", header=None, names=CMAPSS_COLUMNS)
    latest_idx = df.groupby("unit_number")["cycle"].idxmax()
    latest_df = df.loc[latest_idx].sort_values("unit_number").reset_index(drop=True)

    if feature_names:
        missing = [col for col in feature_names if col not in latest_df.columns]
        if missing:
            raise ValueError(f"Missing expected features in test data: {missing}")
        return latest_df[["unit_number", "cycle"] + list(feature_names)]

    return latest_df


def fetch_batch_predictions(
    engine_rows: pd.DataFrame,
    feature_names: list[str],
    api_url: str = DEFAULT_API_URL,
    timeout_sec: float = 15.0,
) -> pd.DataFrame:
    """Send engine feature rows to the live /predict/batch endpoint and merge results."""
    payload = [
        {col: float(row[col]) for col in feature_names}
        for _, row in engine_rows.iterrows()
    ]
    response = requests.post(
        f"{api_url.rstrip('/')}/predict/batch",
        json=payload,
        timeout=timeout_sec,
    )
    response.raise_for_status()
    predictions = response.json()

    if len(predictions) != len(engine_rows):
        raise ValueError(
            f"Expected {len(engine_rows)} predictions, got {len(predictions)}."
        )

    pred_df = pd.DataFrame(predictions)
    result_df = pd.concat(
        [engine_rows[["unit_number", "cycle"]].reset_index(drop=True), pred_df],
        axis=1,
    )
    return result_df


def filter_and_sort_engines(
    df: pd.DataFrame,
    selected_tiers: list[str],
    sort_by: str = "Risk Tier (Red -> Green)",
) -> pd.DataFrame:
    """Filter engine predictions by risk tier and apply requested sort order."""
    filtered = df.copy()
    if selected_tiers:
        filtered = filtered[filtered["risk_tier"].isin(selected_tiers)]

    if sort_by == "Risk Tier (Red -> Green)":
        filtered["_tier_rank"] = filtered["risk_tier"].map(TIER_SORT_ORDER).fillna(99)
        filtered = filtered.sort_values(
            by=["_tier_rank", "predicted_rul", "unit_number"],
            ascending=[True, True, True],
        ).drop(columns=["_tier_rank"])
    elif sort_by == "Predicted RUL (Low -> High)":
        filtered = filtered.sort_values(
            by=["predicted_rul", "unit_number"], ascending=[True, True]
        )
    elif sort_by == "Predicted RUL (High -> Low)":
        filtered = filtered.sort_values(
            by=["predicted_rul", "unit_number"], ascending=[False, True]
        )
    elif sort_by == "Engine ID":
        filtered = filtered.sort_values(by="unit_number", ascending=True)

    return filtered.reset_index(drop=True)


def load_feature_names(metadata_path: Path = DEFAULT_METADATA_PATH) -> list[str]:
    """Load expected feature list from model metadata JSON."""
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    return list(meta["features"])


def main() -> None:
    """Render the Streamlit dashboard for turbofan RUL monitoring."""
    st.set_page_config(page_title="FD001 Turbofan RUL Decision Support", layout="wide")
    st.title("Turbofan RUL Decision-Support Dashboard (C-MAPSS FD001)")
    st.info(
        "Advisory decision-support prototype only. Predictions carry estimation uncertainty "
        "(~17–18 cycles) and training targets above 125 cycles were clipped during model training."
    )

    api_url = st.sidebar.text_input("FastAPI Base URL", value=DEFAULT_API_URL)
    test_path = Path(
        st.sidebar.text_input("FD001 Test File Path", value=str(DEFAULT_TEST_PATH))
    )
    meta_path = Path(
        st.sidebar.text_input("Metadata JSON Path", value=str(DEFAULT_METADATA_PATH))
    )

    if st.sidebar.button("Refresh Predictions from API"):
        st.cache_data.clear()

    try:
        feature_names = load_feature_names(meta_path)
        latest_engines = extract_latest_engine_rows(test_path, feature_names)
        results_df = fetch_batch_predictions(latest_engines, feature_names, api_url=api_url)
    except Exception as exc:
        st.error(f"Could not load live predictions from API: {exc}")
        st.stop()

    # Summary cards
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Engines Monitored", len(results_df))
    c2.metric("Red Tier", int((results_df["risk_tier"] == "Red").sum()))
    c3.metric("Yellow Tier", int((results_df["risk_tier"] == "Yellow").sum()))
    c4.metric("Green Tier", int((results_df["risk_tier"] == "Green").sum()))
    c5.metric("Mean Pred. RUL", f"{results_df['predicted_rul'].mean():.1f} cyc")

    # Controls: filter & sort
    col_f, col_s = st.columns([2, 1])
    with col_f:
        selected_tiers = st.multiselect(
            "Filter by Risk Tier",
            options=["Red", "Yellow", "Green"],
            default=["Red", "Yellow", "Green"],
        )
    with col_s:
        sort_by = st.selectbox(
            "Sort By",
            options=[
                "Risk Tier (Red -> Green)",
                "Predicted RUL (Low -> High)",
                "Predicted RUL (High -> Low)",
                "Engine ID",
            ],
        )

    view_df = filter_and_sort_engines(results_df, selected_tiers, sort_by=sort_by)
    st.dataframe(view_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()