#!/usr/bin/env bash
# Executed only by the single-card MAIN owner.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
: "${QWEN_RUN_EVIDENCE:?}"
[[ $# == 5 && $3 =~ ^[0-3]$ && $4 =~ ^[a-f0-9]{64}$ && $ASCEND_RT_VISIBLE_DEVICES == "$3" ]]
sha256sum --quiet -c launch.sha256
echo "ea86d3b93fb8a5bbde129e8adb4491367b7effbee9fc31a9ffee27c76634f000  $5/tw35/tw_capture.py"|sha256sum --quiet -c -
export PYTHONPATH="$PWD:$5/tw35" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HCCL_DETERMINISTIC=true TORCH_DEVICE_BACKEND_AUTOLOAD=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
fla=$(dirname "$1")/rootfs/usr/local/python3.12.16/lib/python3.12/site-packages/fla_npu/ops/ascendc
echo "65f3e866e852b6f2fb9a8624d16b4c192e4b82b051e55e087c698849a5eb1656  $fla/__init__.py"|sha256sum --quiet -c -
echo "909075ff2b52a715202f61654e0dec2f9a0bc026f4a77ed39a28e778a60c1f4c  $fla/_stable.py"|sha256sum --quiet -c -
exec "$1" -B "$PWD/recent96.py" "$2" "$3" "$4" > "$QWEN_RUN_EVIDENCE/fla94.json"
