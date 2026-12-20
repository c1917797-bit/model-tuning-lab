#!/bin/bash
# Called only by MAIN from a fresh TP4 owner stage. The F argument is unused.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
root=${QWEN_RUN_EVIDENCE:?missing MAIN evidence}
test "$#" = 4
test -d "$root"
test "${ASCEND_RT_VISIBLE_DEVICES:-}" = 0,1,2,3
test -x "$1"
test -f "$3"
[[ "$4" =~ ^[a-f0-9]{64}$ ]]
mkdir -m 700 "$root/results"
export HCCL_DETERMINISTIC=true TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
exec "$1" -B -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 --max-restarts=0 \
  "$here/kprobe25.py" run --plan "$3" --pin "$4" --out "$root/results"
