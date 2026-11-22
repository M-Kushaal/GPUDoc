#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
export HF_HUB_OFFLINE=1
export DR_GPU_PIPELINE="\${DR_GPU_PIPELINE:-$root/scripts}"
export DR_GPU_BASE="\${DR_GPU_BASE:?Set the local Llama base directory}"
export DR_GPU_TEMPORAL="\${DR_GPU_TEMPORAL:?Set the local OpenTSLM checkpoint path}"
export DR_GPU_SCALER="\${DR_GPU_SCALER:-$root/demo/scaler.json}"
export DR_GPU_FACTUAL_CHECKPOINT="\${DR_GPU_FACTUAL_CHECKPOINT:?Set the factual-LoRA checkpoint path}"
export DR_GPU_Q6_DEMO="\${DR_GPU_Q6_DEMO:-$root/demo/window.jsonl}"
exec "\${DR_GPU_PYTHON:-python}" -u "$root/telemetry-replay/server.py"
