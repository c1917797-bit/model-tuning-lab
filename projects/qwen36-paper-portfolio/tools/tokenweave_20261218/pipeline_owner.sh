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
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
vendor=$(dirname "$1")/rootfs/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
test -d "$vendor/op_impl"
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
exec "$1" -B -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 --max-restarts=0 \
    "$here/tw_pipeline.py" "$2" "$root/results" --plan-sha "$3"
