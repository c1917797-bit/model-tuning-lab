#!/bin/bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
root=${QWEN_RUN_EVIDENCE:?missing MAIN evidence}
test "$#" = 2
test -x "$1"
test "$ASCEND_RT_VISIBLE_DEVICES" = 0
echo "7a5732aaee29055e5ce2a64642ac4aa14f1e26ac71d677c38acb3886add37805  $here/local40.py" |sha256sum --quiet -c -
export HCCL_DETERMINISTIC=true TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
vendor=$(dirname "$1")/rootfs/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
test -d "$vendor/op_impl"
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
set -C
exec "$1" -B "$here/local40.py" "$2" run > "$root/layer.json"
