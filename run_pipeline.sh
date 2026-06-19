#!/usr/bin/env bash
# Use the project venv (avoids broken conda base PyTorch).
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  echo "Creating .venv..."
  python3 -m venv .venv 2>/dev/null || \
    /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi
exec .venv/bin/python data_pipeline.py "$@"
