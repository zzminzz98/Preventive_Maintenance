import importlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

# Streamlit puts only src/ on sys.path; add the repo root so `import src.api` works.
_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd
import requests
import streamlit as st

try:
    from src.auth import authenticate, is_locked_out, load_accounts
except ModuleNotFoundError:  # run as a plain script from inside src/
    from auth import authenticate, is_locked_out, load_accounts

DEFAULT_API_URL = os.getenv("RUL_API_URL", "http://127.0.0.1:8000")
DEFAULT_TEST_PATH = Path("CMAPSSData/test_FD001.txt")
DEFAULT_METADATA_PATH = Path("models/model_metadata.json")

CMAPSS_COLUMNS = (
    ["unit_number", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

TIER_SORT_ORDER = {"Red": 0, "Yellow": 1, "Green": 2}

# Hosted mode: one process runs both the API and the dashboard (RUL_EMBED_API=1).
# Set RUL_API_APP to "package.module:attribute" of your FastAPI app object, or of a
# zero-argument factory such as create_app.
def _setting(name: str, default: str = "") -> str:
    """Read a setting from the environment, falling back to Streamlit secrets."""
    value = os.getenv(name)
    if value:
        return value
    try:
        return str(st.secrets[name])
    except Exception:
        return default


EMBED_API = _setting("RUL_EMBED_API") == "1"
API_APP_SPEC = _setting("RUL_API_APP", "src.api:create_app")
EMBED_PORT = 8000


def _load_accounts_from_settings() -> dict[str, str]:
    """Read AUTH_ACCOUNTS from the environment, falling back to Streamlit secrets."""
    accounts = load_accounts()
    if accounts:
        return accounts
    try:
        return load_accounts({"AUTH_ACCOUNTS": str(st.secrets["AUTH_ACCOUNTS"])})
    except Exception:
        return {}


def require_login() -> bool:
    """Show the sign-in form until valid credentials are given; return True when signed in."""
    if st.session_state.get("auth_email"):
        st.sidebar.caption(f"Signed in as {st.session_state['auth_email']}")
        if st.sidebar.button("Sign out"):
            st.session_state.clear()
            st.rerun()
        return True

    accounts = _load_accounts_from_settings()
    st.title("Turbofan RUL Decision-Support Dashboard")
    if not accounts:
        st.error("Login is not configured. Set AUTH_ACCOUNTS before using this dashboard.")
        return False

    failed = st.session_state.get("failed_attempts", 0)
    last_ts = st.session_state.get("last_failure_ts")
    if is_locked_out(failed, last_ts, time.time()):
        st.error("Too many failed attempts. Please wait a minute and try again.")
        return False
    if failed >= 5 and last_ts is not None:  # lockout window has passed
        st.session_state["failed_attempts"] = 0

    with st.form("login_form"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        if authenticate(email, password, accounts):
            st.session_state["auth_email"] = email.strip().lower()
            st.session_state["failed_attempts"] = 0
            st.rerun()
        st.session_state["failed_attempts"] = st.session_state.get("failed_attempts", 0) + 1
        st.session_state["last_failure_ts"] = time.time()
        st.error("Invalid email or password.")
    return False


@st.cache_resource
def _start_embedded_api() -> bool:
    """Start the FastAPI app in a background thread once per server process."""
    import uvicorn

    module_name, _, attr = API_APP_SPEC.partition(":")
    target = getattr(importlib.import_module(module_name), attr or "app")
    app = target() if callable(target) and not hasattr(target, "router") else target
    config = uvicorn.Config(app, host="127.0.0.1", port=EMBED_PORT, log_level="info")
    server = uvicorn.Server(config)
    errors: list[str] = []

    def _run() -> None:
        try:
            server.run()
        except BaseException as exc:  # report startup crashes to the page
            errors.append(f"{type(exc).__name__}: {exc}")

    threading.Thread(target=_run, daemon=True).start()
    last = "no response"
    for _ in range(100):
        if errors:
            raise RuntimeError(f"Embedded API crashed on startup: {errors[0]}")
        try:
            resp = requests.get(f"http://127.0.0.1:{EMBED_PORT}/health", timeout=1)
            if resp.ok:
                return True
            last = f"/health returned {resp.status_code}: {resp.text[:300]}"
        except requests.RequestException as exc:
            last = str(exc)
        time.sleep(0.3)
    if server.should_exit or not server.started:
        raise RuntimeError(f"Embedded API never started listening (last: {last}).")
    raise RuntimeError(f"Embedded API started but unhealthy (last: {last}).")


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


def _format_top_feature(val: Any) -> str:
    """Format top contributing feature dict or value into readable text."""
    if isinstance(val, dict):
        feat = val.get("feature", "unknown")
        imp = val.get("importance")
        return f"{feat} ({imp})" if imp is not None else str(feat)
    return str(val) if val is not None else "n/a"


def _format_warnings(val: Any) -> str:
    """Format out-of-range warnings list into compact table text."""
    if isinstance(val, list):
        return "; ".join(str(item) for item in val) if val else "None"
    return str(val) if val else "None"


def prepare_display_table(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize prediction columns, uncertainty band, top feature, and warnings for display."""
    display = df.copy()

    if "uncertainty_band" in display.columns:
        display["uncertainty_band_str"] = display["uncertainty_band"].apply(
            lambda band: (
                f"[{band.get('lower_bound')}, {band.get('upper_bound')}] "
                f"(+/- {band.get('plus_minus_cycles')} cyc)"
                if isinstance(band, dict)
                else str(band)
            )
        )
    else:
        display["uncertainty_band_str"] = "n/a"

    if "most_important_feature" in display.columns:
        display["top_feature"] = display["most_important_feature"].apply(_format_top_feature)
    else:
        display["top_feature"] = "n/a"

    if "warnings" in display.columns:
        display["range_warnings"] = display["warnings"].apply(_format_warnings)
    else:
        display["range_warnings"] = "None"

    preferred_cols = [
        col
        for col in [
            "unit_number",
            "cycle",
            "predicted_rul",
            "uncertainty_band_str",
            "risk_tier",
            "recommended_action",
            "top_feature",
            "range_warnings",
            "model_version",
        ]
        if col in display.columns
    ]
    extra_cols = [
        col
        for col in display.columns
        if col not in preferred_cols and col not in {"uncertainty_band", "most_important_feature", "warnings"}
    ]
    return display[preferred_cols + extra_cols]


def filter_and_sort_engines(
    df: pd.DataFrame,
    selected_tiers: list[str],
    sort_by: str = "Risk Tier (Red -> Green)",
) -> pd.DataFrame:
    """Filter engine predictions by risk tier and apply requested sort order."""
    filtered = df.copy()
    if selected_tiers and "risk_tier" in filtered.columns:
        filtered = filtered[filtered["risk_tier"].isin(selected_tiers)]

    if sort_by == "Risk Tier (Red -> Green)" and "risk_tier" in filtered.columns:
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
    if not require_login():
        st.stop()
    if EMBED_API:
        _start_embedded_api()
    st.title("Turbofan RUL Decision-Support Dashboard (C-MAPSS FD001)")
    st.info(
        "Advisory decision-support only (human verification required). "
        "Predictions carry an approximate uncertainty band (+/- RMSE cycles), and training targets "
        "above 125 cycles were clipped during model training (saturation near 125 cycles)."
    )
    st.caption(
        "Advisory estimates are not automated maintenance commands. Review uncertainty bounds, "
        "top contributing features, and out-of-range sensor warnings per engine before acting."
    )

    if EMBED_API:
        # Hosted: fixed server-side paths, no user-editable URLs or file paths.
        api_url = f"http://127.0.0.1:{EMBED_PORT}"
        test_path = DEFAULT_TEST_PATH
        meta_path = DEFAULT_METADATA_PATH
    else:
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

    filtered_raw_df = filter_and_sort_engines(results_df, selected_tiers, sort_by=sort_by)
    view_df = prepare_display_table(filtered_raw_df)
    st.dataframe(view_df, use_container_width=True, hide_index=True)

    # Per-engine detail view
    if not filtered_raw_df.empty:
        st.subheader("Engine Detail View")
        unit_options = filtered_raw_df["unit_number"].tolist()
        selected_unit = st.selectbox("Select Engine Unit", options=unit_options)
        row = filtered_raw_df[filtered_raw_df["unit_number"] == selected_unit].iloc[0]

        d1, d2, d3 = st.columns(3)
        d1.metric("Predicted RUL", f"{row.get('predicted_rul', 'n/a')} cyc")
        d2.metric("Risk Tier", str(row.get("risk_tier", "n/a")))
        d3.metric("Top Feature", _format_top_feature(row.get("most_important_feature")))

        band = row.get("uncertainty_band")
        if isinstance(band, dict):
            st.write(
                f"**Approximate Uncertainty Band:** [{band.get('lower_bound')}, {band.get('upper_bound')}] cycles "
                f"(+/- {band.get('plus_minus_cycles')} RMSE cycles)"
            )

        if row.get("recommended_action"):
            st.write(f"**Recommended Action:** {row.get('recommended_action')}")

        if row.get("advisory_note"):
            st.write(f"**Saturation / Advisory Note:** {row.get('advisory_note')}")

        row_warnings = row.get("warnings")
        if isinstance(row_warnings, list) and row_warnings:
            st.warning("Out-of-range feature warnings:\n- " + "\n- ".join(str(w) for w in row_warnings))
        else:
            st.success("No out-of-range feature warnings for this engine.")


if __name__ == "__main__":
    main()