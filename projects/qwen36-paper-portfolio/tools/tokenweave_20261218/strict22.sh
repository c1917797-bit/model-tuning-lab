#!/bin/bash
# New MAIN TP4 owner only. Environment overrides die with each process.
[[ ${BASH_SOURCE[0]} == "$0" ]] || return 1
set -euo pipefail
set -C
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
root=${QWEN_RUN_EVIDENCE:?missing MAIN evidence}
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
test -f "$Q38_VARIANT/LEAN_VARIANT.json"
out=$root/results
mkdir -m 700 "$out"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
for arm in true strict; do
    mkdir -m 700 "$out/$arm"
    rc=0
    env HCCL_DETERMINISTIC="$arm" "$1" -B -m torch.distributed.run \
        --standalone --nnodes=1 --nproc-per-node=4 --max-restarts=0 \
        "$here/strict22.py" "$2" --arm "$arm" --out "$out/$arm" --pin "$3" \
        >"$out/$arm.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" >"$out/$arm.rc"
    printf 'arm=%s torchrun_rc=%s\n' "$arm" "$rc"
    if (( rc != 0 )); then break; fi
done
# No torch imports or device work in this last step. Re-audit with C and
# OWNER/results after release for independent source/RAW/owner verification.
exec python3 -B "$here/strict22.py" "$2" "$out" --pending --pin "$3" >"$out/verdict.json"
