#!/usr/bin/env bash
# Builds CENG463_Midterm_<StudentID>.zip (without raw data). Put the LaTeX source and PDF in report/ first.
set -euo pipefail
cd "$(dirname "$0")/.."
STUDENT_ID="${1:-300201052}"
ARCHIVE="CENG463_Midterm_${STUDENT_ID}.zip"
PYTHON="${PYTHON:-.venv/Scripts/python}"
[ -x "$PYTHON" ] || PYTHON=".venv/bin/python"
mkdir -p report
rm -f "$ARCHIVE"
"$PYTHON" - "$ARCHIVE" <<'EOF'
import sys, zipfile
from pathlib import Path
items = ["report", "src", "tests", "results", "scripts", "requirements.txt", "requirements-lock.txt", "README.md",
         "docs/CENG463_Midterm_ClaudeCode_Prompt.md", "data/raw/CHECKSUMS.txt", "data/splits"]
with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED) as archive:
    for item in map(Path, items):
        paths = [item] if item.is_file() else [path for path in item.rglob("*") if path.is_file()]
        for path in paths:
            if "__pycache__" not in path.parts and "checkpoints" not in path.parts and path.suffix != ".zip":
                archive.write(path, path.as_posix())
print(f"Wrote {sys.argv[1]}")
EOF
