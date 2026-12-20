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
plan=${7:-"$here/tw22-hold-plan.json"}
test -f "$plan"
test ! -L "$plan"
out=$root/results
mkdir -m 700 "$out"
cat "$plan" >"$out/plan.json"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
mkdir -m 700 "$out/true"
rc=0
env PYTHONNOUSERSITE=1 HCCL_DETERMINISTIC=true "$1" -B -m torch.distributed.run \
    --standalone --nnodes=1 --nproc-per-node=4 --max-restarts=0 \
    "$here/tree_hold22.py" "$2" --out "$out/true" --pin "$3" \
    >"$out/true.log" 2>&1 || rc=$?
printf '%s\n' "$rc" >"$out/true.rc"
printf 'arm=true torchrun_rc=%s\n' "$rc"
# No torch imports or device work in this last step. Re-audit with C and
# OWNER/results after release for independent source/RAW/owner verification.
exec env -u PYTHONNOUSERSITE python3 -B "$here/tree_hold22.py" "$2" "$out" --pending --pin "$3" >"$out/verdict.json"
