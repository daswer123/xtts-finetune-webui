#!/usr/bin/env bash
set -euo pipefail

# Enable resolution of libcudnn_ops_infer.so.8 when present
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/app/xtts-finetune-webui/.local/lib/python3.11/site-packages/torch/lib:/app/xtts-finetune-webui/.local/lib/python3.11/site-packages/nvidia/cudnn/lib"

exec python3 xtts_demo.py --host 0.0.0.0 --port "${PORT:-5003}" "$@"
