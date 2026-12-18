#!/bin/bash
# Called only by MAIN after the independent capture audit.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
root=${QWEN_RUN_EVIDENCE:?missing MAIN evidence}
test -d "$root" && test "${ASCEND_RT_VISIBLE_DEVICES:-}" = 0,1,2,3
test -x "$1" && test -d "$2" && [[ "$3" =~ ^[a-f0-9]{64}$ ]]
mkdir -m 700 "$root/results"
export HCCL_DETERMINISTIC=true TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONNOUSERSITE=1
exec "$1" -B -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 --max-restarts=0 \
    "$here/tw_partition.py" "$2" "$root/results" --plan-sha "$3"
