#!/usr/bin/env bash
set -euo pipefail

# XTTS Fine-tune WebUI v2.0.0 installer (FastAPI + embedded SPA, 0 Node.js required)
# Usage:
#   bash install.sh              -> CUDA 12.4 PyTorch (default, NVIDIA GPU)
#   bash install.sh --cuda cu121 -> Specific CUDA wheel tag (cu118, cu121, cu124)
#   bash install.sh --cpu        -> CPU-only PyTorch (no GPU required)

TORCH_BACKEND="${TORCH_BACKEND:-cu124}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --cpu|cpu)
            TORCH_BACKEND="cpu"
            shift
            ;;
        --cuda)
            TORCH_BACKEND="${2:-cu124}"
            shift 2
            ;;
        cu118|cu121|cu124|cu128)
            TORCH_BACKEND="$1"
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: bash install.sh [--cpu | --cuda cu118|cu121|cu124|cu128]"
            exit 1
            ;;
    esac
done

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN="python"
fi

if [[ ! -d venv ]]; then
    "$PYTHON_BIN" -m venv venv
fi
# shellcheck disable=SC1091
source venv/bin/activate

python -m pip install --upgrade pip

echo "Installing PyTorch (${TORCH_BACKEND})..."
pip install torch torchvision torchaudio --index-url "https://download.pytorch.org/whl/${TORCH_BACKEND}"

echo "Installing XTTS Fine-tune WebUI v2 dependencies..."
pip install -r requirements.txt

echo "Launching XTTS Fine-tune WebUI v2 on http://127.0.0.1:5003 ..."
python xtts_demo.py
