import hmac
import os

DEFAULT_MAX_BATCH_SIZE = 1000


def get_configured_api_key() -> str | None:
    """Return configured API key from environment, or None if auth is disabled."""
    key = os.getenv("RUL_API_KEY", "").strip()
    return key if key else None


def get_max_batch_size() -> int:
    """Return maximum allowed batch size from environment (default 1000)."""
    raw = os.getenv("RUL_MAX_BATCH_SIZE", str(DEFAULT_MAX_BATCH_SIZE)).strip()
    try:
        val = int(raw)
        return val if val > 0 else DEFAULT_MAX_BATCH_SIZE
    except ValueError:
        return DEFAULT_MAX_BATCH_SIZE


def is_api_key_valid(provided_key: str | None, expected_key: str | None) -> bool:
    """Compare API keys using constant-time comparison when auth is enabled."""
    if not expected_key:
        return True
    if not provided_key:
        return False
    return hmac.compare_digest(provided_key.encode("utf-8"), expected_key.encode("utf-8"))