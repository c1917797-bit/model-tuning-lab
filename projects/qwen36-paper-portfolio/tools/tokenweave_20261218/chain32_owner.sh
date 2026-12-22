#!/bin/bash
# Called only by MAIN from a fresh TP4 owner stage.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
root=${QWEN_RUN_EVIDENCE:?missing MAIN evidence}
test "$#" = 8 || test "$#" = 9
test -d "$root"
test "${ASCEND_RT_VISIBLE_DEVICES:-}" = 0,1,2,3
test -x "$1"
test -d "$2"
[[ "$3" =~ ^[a-f0-9]{64}$ ]]
export Q38_TW_LIB=${4:?missing original capture helpers}
export Q38_FFN_LIB=${5:?missing FFN replay helpers}
export Q38_VARIANT=${6:?missing depth-six-buffer deployment}
test -f "$Q38_TW_LIB/tw_inputs.py"
test -f "$Q38_FFN_LIB/ffn_replay.py"
test -f "$Q38_VARIANT/../tw22stack/tw_lean.py"
for f in depth_replay.py depth_owner.sh tri_tree22.py tri21_flow.py xy23.py xy23_owner.sh hyper24.py smooth25.py grid25.py join25.py join25_owner.sh smooth25_owner.sh gatecost26.py gatecost26_owner.sh overlap26.py gatecost26_owner.sh mix27.py; do
    test -f "$here/$f"
done
test -f "$here/chain32.py"
extra=()
if (( $# == 9 ));then
    test -d "$9"
    extra=(--screen "$9")
fi
mkdir -m 700 "$root/results"
export HCCL_DETERMINISTIC=true TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
vendor=$(dirname "$1")/rootfs/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
test -d "$vendor/op_impl"
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
exec "$1" -B -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 --max-restarts=0 \
  "$here/chain32.py" "$2" --out "$root/results" --pin "$3" --base "$7" --layout "$8" "${extra[@]}"
