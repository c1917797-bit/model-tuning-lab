#!/usr/bin/env bash
# S112 is an isolated MAIN single-card payload. Only the current owner is writable.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
: "${QWEN_RUN_EVIDENCE:?}"
[[ $# == 5 && $3 =~ ^[0-3]$ && $5 =~ ^[a-f0-9]{64}$ && $ASCEND_RT_VISIBLE_DEVICES == "$3" ]]
echo "$5  launch.sha256" | sha256sum --quiet -c -
sha256sum --quiet -c launch.sha256
echo "ea86d3b93fb8a5bbde129e8adb4491367b7effbee9fc31a9ffee27c76634f000  $4/tw35/tw_capture.py" | sha256sum --quiet -c -
export PYTHONPATH="$4/tw75-fia.lKVb3pqE:$4/tw35" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HCCL_DETERMINISTIC=true TORCH_DEVICE_BACKEND_AUTOLOAD=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
exec "$1" -B "$PWD/fia112.py" run "$3" "$2"
