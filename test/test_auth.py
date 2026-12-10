import json

from src.auth import (
    MAX_FAILED_ATTEMPTS,
    LOCKOUT_SECONDS,
    authenticate,
    hash_password,
    is_locked_out,
    load_accounts,
    verify_password,
)

ACCOUNTS = {
    "panel@example.com": hash_password("primary-pass", iterations=1000),
    "panel.backup@example.com": hash_password("backup-pass", iterations=1000),
}


def test_hash_is_salted_and_verifies():
    first = hash_password("secret", iterations=1000)
    second = hash_password("secret", iterations=1000)
    assert first != second
    assert verify_password("secret", first)
    assert not verify_password("Secret", first)


def test_both_panel_credentials_are_accepted():
    assert authenticate("panel@example.com", "primary-pass", ACCOUNTS)
    assert authenticate("panel.backup@example.com", "backup-pass", ACCOUNTS)


def test_wrong_password_unknown_email_and_empty_are_rejected():
    assert not authenticate("panel@example.com", "backup-pass", ACCOUNTS)
    assert not authenticate("nobody@example.com", "primary-pass", ACCOUNTS)
    assert not authenticate("", "", ACCOUNTS)


def test_email_is_case_and_space_insensitive():
    assert authenticate("  PANEL@Example.com ", "primary-pass", ACCOUNTS)


def test_malformed_hash_never_matches():
    assert not verify_password("x", "plaintext")
    assert not verify_password("x", "md5$1$a$b")
    assert not verify_password("x", "pbkdf2_sha256$notint$a$b")


def test_load_accounts_from_environment():
    env = {"AUTH_ACCOUNTS": json.dumps({"A@x.com": "h1"})}
    assert load_accounts(env) == {"a@x.com": "h1"}
    assert load_accounts({}) == {}
    assert load_accounts({"AUTH_ACCOUNTS": "not json"}) == {}
    assert load_accounts({"AUTH_ACCOUNTS": "[1, 2]"}) == {}


def test_lockout_after_repeated_failures():
    assert not is_locked_out(MAX_FAILED_ATTEMPTS - 1, 100.0, 101.0)
    assert is_locked_out(MAX_FAILED_ATTEMPTS, 100.0, 101.0)
    assert not is_locked_out(MAX_FAILED_ATTEMPTS, 100.0, 100.0 + LOCKOUT_SECONDS)
