#!/usr/bin/env bash
# MAIN single-card payload. The absolute run directory is assigned by MAIN.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
: "${QWEN_RUN_EVIDENCE:?require MAIN single owner}"
[[ $# == 8 && $1 =~ ^[2-5]$ && $2 =~ ^[a-f0-9]{64}$ && -x "$3" && -d "$4/tw35" ]]
[[ "$ASCEND_RT_VISIBLE_DEVICES" == "$(($1-2))" ]]
echo "$2  launch.sha256" | sha256sum --quiet -c -
sha256sum --quiet -c launch.sha256
export Q38_TW_LIB="$4/tw35" PYTHONPATH="$PWD:$4/tw35"
export HCCL_DETERMINISTIC=true TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
echo "ea86d3b93fb8a5bbde129e8adb4491367b7effbee9fc31a9ffee27c76634f000  $4/tw35/tw_capture.py" | sha256sum --quiet -c -
exec "$3" -B "$PWD/replay105.py" run "$1" "$5" "$6" "$7" "$8"
