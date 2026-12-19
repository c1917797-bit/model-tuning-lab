#!/bin/bash
# Called only by MAIN from a fresh TP4 owner stage.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
root=${QWEN_RUN_EVIDENCE:?missing MAIN evidence}
test -d "$root" && test "${ASCEND_RT_VISIBLE_DEVICES:-}" = 0,1,2,3
test -x "$1" && test -d "$2" && [[ "$3" =~ ^[a-f0-9]{64}$ ]]
export Q38_TW_LIB=${4:?missing original capture helpers}
export Q38_FFN_LIB=${5:?missing FFN replay helpers}
export Q38_VARIANT=${6:?missing depth-six-buffer deployment}
test -f "$Q38_TW_LIB/tw_inputs.py" && test -f "$Q38_FFN_LIB/ffn_replay.py"
test -f "$Q38_VARIANT/LEAN_VARIANT.json" && test -f "$Q38_VARIANT/tw_lean.py"
test -f "$here/depth_replay.py" && test -f "$here/depth_owner.sh"
test -f "$here/alt_edge.py" && test -f "$here/tail21_flow.py"
test -f "$here/paper21_replay.py"
mkdir -m 700 "$root/results"
export HCCL_DETERMINISTIC=true TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
vendor=$(dirname "$1")/rootfs/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
test -d "$vendor/op_impl"
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
exec "$1" -B -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 --max-restarts=0 \
  "$here/tail21_replay.py" "$2" --out "$root/results" --pin "$3"
