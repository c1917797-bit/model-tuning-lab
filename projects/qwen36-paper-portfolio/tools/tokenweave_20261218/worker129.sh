#!/usr/bin/env bash
# S129 callbacks are local, pinned and offline. No external model or agent.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
J="$PWD"
: "${QWEN_RUN_EVIDENCE:?require single MAIN owner}" "${PY:?}" "${T:?}" "${R:?}" "${D:?}"
[[ $# == 3 && $1 =~ ^(cal|crc)$ && "$2" =~ ^2$ && $3 =~ ^[a-f0-9]{64}$ ]]
[[ "$ASCEND_RT_VISIBLE_DEVICES" == "$(($2-2))" ]]
echo "$3  launch.sha256"|sha256sum --quiet -c -
sha256sum --quiet -c launch.sha256
sha256sum --quiet -c external.sha256
export PYTHONPATH="$J:$D/tw35" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HCCL_DETERMINISTIC=true TORCH_DEVICE_BACKEND_AUTOLOAD=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
export TRITON_CACHE_DIR="$J/cache-$1"
mkdir -m 700 "$TRITON_CACHE_DIR"
if [[ $1 == cal ]];then
    cd "$J/src/native"
    exec "$PY" -B "$J/evaluate129.py" calibrate --campaign "$QWEN_RUN_EVIDENCE/campaign.json"
fi
echo "${CRC129_PIN:?}  crc.sha256"|sha256sum --quiet -c -
sha256sum --quiet -c crc.sha256
export PYTHONPATH="$PYTHONPATH:$R:$R/evo_optimization/src"
exec "$PY" -B xy_posix30.py --plugin "$R" --campaign "$J/campaign.json" --source "$J/src/native" \
    --candidate "$J/src/common" --candidate "$J/src/prefetch" --candidate "$J/src/common64" --candidate "$J/src/prefetch64" \
    --reference "$J/reference.json" --profile "$T/profile/3a416cc3f96f9345266ac795106b10071c89fb4f8d931c5b75456ad45198bef9/profile.json" --root "$J/crc129"
