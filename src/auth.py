"""Credential checking for the dashboard login (standard library only)."""
import base64
import hashlib
import hmac
import json
import os
from collections.abc import Mapping
from functools import cache

ITERATIONS = 240_000
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_SECONDS = 60
_ALGORITHM = "pbkdf2_sha256"


def _b64(raw: bytes) -> str:
    """Encode bytes as ASCII base64 text."""
    return base64.b64encode(raw).decode("ascii")


def hash_password(
    password: str, salt: bytes | None = None, iterations: int = ITERATIONS
) -> str:
    """Return a salted PBKDF2-SHA256 hash string for a password."""
    if not password:
        raise ValueError("Password must not be empty.")
    salt_bytes = salt if salt is not None else os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, iterations)
    return f"{_ALGORITHM}${iterations}${_b64(salt_bytes)}${_b64(digest)}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Check a password against a stored hash; malformed hashes never match."""
    try:
        algorithm, iterations_text, salt_b64, digest_b64 = stored_hash.split("$")
        if algorithm != _ALGORITHM:
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(digest_b64)
        candidate = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, int(iterations_text)
        )
    except (ValueError, TypeError, AttributeError):
        return False
    return hmac.compare_digest(candidate, expected)


@cache
def _dummy_hash() -> str:
    """Hash used to spend equal time when an email is unknown."""
    return hash_password("not-a-real-password", salt=b"0" * 16)


def authenticate(email: str, password: str, accounts: Mapping[str, str]) -> bool:
    """Return True when the email is registered and the password matches its hash."""
    key = (email or "").strip().lower()
    stored = accounts.get(key)
    if stored is None:
        verify_password(password or "", _dummy_hash())
        return False
    return verify_password(password or "", stored)


def load_accounts(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Read {email: password_hash} from the AUTH_ACCOUNTS JSON setting."""
    source = os.environ if env is None else env
    raw = source.get("AUTH_ACCOUNTS", "")
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k).strip().lower(): str(v) for k, v in data.items()}


def is_locked_out(failed_attempts: int, last_failure_ts: float | None, now: float) -> bool:
    """Return True while a session is locked after too many failed sign-ins."""
    if last_failure_ts is None or failed_attempts < MAX_FAILED_ATTEMPTS:
        return False
    return (now - last_failure_ts) < LOCKOUT_SECONDS
