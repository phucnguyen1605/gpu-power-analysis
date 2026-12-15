#!/usr/bin/env bash
# Rebuild the data, the numbers and the figures of the revised report.
# Run from anywhere: ./final/run_all.sh  (uses the repository's .venv)
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src"
PY="../.venv/bin/python"
"$PY" scripts/01_preprocess.py
"$PY" scripts/report_overview.py
"$PY" scripts/report_preprocessing.py
"$PY" scripts/report_scope_check.py
"$PY" scripts/report_descriptive.py
"$PY" scripts/report_two_sample.py
"$PY" scripts/report_anova_one_way.py
"$PY" scripts/report_anova_two_way.py
"$PY" scripts/report_regression.py
"$PY" -m pytest -q tests
