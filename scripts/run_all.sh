#!/usr/bin/env bash
# Runs every step in order from the repository root. Pass --force to re-run the final test evaluations (logged).
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/Scripts/python}"
[ -x "$PYTHON" ] || PYTHON=".venv/bin/python"
"$PYTHON" src/download_data.py --skip-existing
"$PYTHON" src/env_info.py
"$PYTHON" -m pytest tests -q
"$PYTHON" src/q1_data_leakage.py
"$PYTHON" src/q2_classifiers.py
"$PYTHON" src/q3_regression.py "$@"
"$PYTHON" src/q4_trees_ensembles.py
"$PYTHON" src/q5_selection.py "$@"
