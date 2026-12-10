"""Create the AUTH_ACCOUNTS value for the dashboard login.

Usage (from the repository root):
    python scripts/make_password_hash.py panel1@example.com panel2@example.com

You are asked for each password without it being shown. Copy the printed JSON
into your host's secrets (never commit it).
"""
import getpass
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.auth import hash_password  # noqa: E402


def main(emails: list[str]) -> int:
    """Prompt for one password per email and print the AUTH_ACCOUNTS JSON."""
    if not emails:
        print("Usage: python scripts/make_password_hash.py EMAIL [EMAIL ...]")
        return 1
    accounts = {}
    for email in emails:
        password = getpass.getpass(f"Password for {email}: ")
        if getpass.getpass("Repeat password: ") != password:
            print("Passwords did not match.")
            return 1
        accounts[email.strip().lower()] = hash_password(password)
    print("\nAUTH_ACCOUNTS value:\n")
    print(json.dumps(accounts))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
