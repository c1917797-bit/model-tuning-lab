#!/usr/bin/env bash
# Keep this script beside joint41.py in a fresh directory, outside the
# unchanged chain37 helper tree. SCREEN denotes a NEW joint41 screen.
# plan  D o|ou [SCREEN/results]
# run   D o|ou PIN PY [SCREEN/results]      # MAIN TP4 payload only
# audit D o|ou PIN OWNER/results [SCREEN/results]
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
action=$1
D=$(realpath -e "$2")
mode=$3
shift 3
[[ "$mode" == o || "$mode" == ou ]]
r=$(dirname "$D")
P="$D/tw32chain.T1Lr09qH"
cd "$P"
sha256sum --quiet -c - <<'HASH'
6659f3f3383e79f4f0887470737a186bc65b054f2ad8ff26bf115567e6e41c05  seed.sha256
789d5800618ab756c385071e702cd3b35c29a7d213c7bff04325f76c8f8bde19  select37.py
07ee6f9b8ab780df5e83dfefc4ea3b4333a96ad74403d34c099b442c7b03967b  select37_owner.sh
c8ba333f12383807ed4500c1d7a700e4dbc27f40f8bab023b9b61b260926d8a2  chain32.py
HASH
sha256sum --quiet -c seed.sha256
export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
export Q38_TILE28=Z Q38_BA_FMT=2 PYTHONPATH="$P" PYTHONDONTWRITEBYTECODE=1
case "$action" in
    plan) ;;
    audit|run)
        pin=$1
        path=$2
        [[ "$pin" =~ ^[a-f0-9]{64}$ ]]
        shift 2 ;;
    *) exit 64 ;;
esac
test "$#" -le 1
C="$r/q38tw-frame03.RBT4Om1Z/candidate"
opts=()
if (( $# == 1 ));then
    test -d "$1"
    C="$r/tw28-capture.DAkiLSgt/candidate"
    opts=(--screen "$1")
fi
entry=("$here/joint41.py" "$mode" "$C" "${opts[@]}")
case "$action" in
    plan) exec python3 -B "${entry[@]}" ;;
    audit) exec python3 -B "$here/joint41.py" "$mode" "$C" "$path" --pin "$pin" "${opts[@]}" ;;
esac
root=${QWEN_RUN_EVIDENCE:?missing MAIN evidence}
test -d "$root"
test "${ASCEND_RT_VISIBLE_DEVICES:-}" = 0,1,2,3
test -x "$path"
export HCCL_DETERMINISTIC=true TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
vendor=$(dirname "$path")/rootfs/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
test -d "$vendor/op_impl"
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
mkdir -m 700 "$root/results"
exec "$path" -B -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 --max-restarts=0 \
    "${entry[@]}" --out "$root/results" --pin "$pin"
