#!/usr/bin/env bash
set -euo pipefail

if [[ ! -d venv ]]; then
    echo "Virtual environment 'venv' not found. Run 'bash install.sh' first."
    exit 1
fi

# shellcheck disable=SC1091
source venv/bin/activate

python xtts_demo.py "$@"
