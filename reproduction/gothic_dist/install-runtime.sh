#!/usr/bin/env bash
set -euo pipefail
python -m pip install uv==0.13.9
uv python install 3.8.20
PYTHON38="$(uv python find 3.8.20)" bash reproduction/install_tacl.sh "$RUNNER_TEMP/tacl"
