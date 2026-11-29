#!/usr/bin/env bash
set -euo pipefail

mkdir -p reports
PYTHONPATH=. .venv/bin/python scripts/check_code_quality.py
PYTHONPATH=. .venv/bin/pytest test -v --junitxml=reports/test_report.xml