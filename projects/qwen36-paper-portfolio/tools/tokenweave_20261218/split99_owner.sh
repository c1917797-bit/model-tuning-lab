#!/usr/bin/env bash
# S99. Run only under MAIN, plan and review without a device.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
action=$1
D=$(realpath -e "$2")
shift 2
r=$(dirname "$D")
case "$action" in
  plan) [[ $# == 0 ]] ;;
  run|audit) [[ $# == 2 ]] ;;
  *) exit 64 ;;
esac
export Q38_EXCHANGE_TREE="$D/tw22route/tw22-tree-audit.json"
prev="$D/tw92-aiv.HGLWt9ZZ"
echo "5005f2df217bd0a2d40e2e9e7ff058a7c94d1b3bf774589ef3e201b163c6f204  $prev/flux92.py"|sha256sum --quiet -c -
P="$D/tw32chain.T1Lr09qH"
cd "$P"
sha256sum --quiet -c - <<'HASH'
6659f3f3383e79f4f0887470737a186bc65b054f2ad8ff26bf115567e6e41c05  seed.sha256
0f283f2fe8cb955de87ea5415faac1d09131cedd310fb9383f7828d2e5189dd3  cost34.py
d6839f9ee730dc486c11efe8a9f846a43d618e7a4dbdd5afc96606b87a576a23  cost34_owner.sh
ff90e9ea3b76ff44b39d958d4875eb25efdb3e00ebebde9eecc4c40e6a3d0e49  exchange34.py
358eccd522dfe6d9c27a12a03c09059012bbff7f3f017569abb8402fed8038e9  rs34.py
789d5800618ab756c385071e702cd3b35c29a7d213c7bff04325f76c8f8bde19  select37.py
07ee6f9b8ab780df5e83dfefc4ea3b4333a96ad74403d34c099b442c7b03967b  select37_owner.sh
c8ba333f12383807ed4500c1d7a700e4dbc27f40f8bab023b9b61b260926d8a2  chain32.py
HASH
sha256sum --quiet -c seed.sha256
export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
export PYTHONPATH="$P:$prev" PYTHONDONTWRITEBYTECODE=1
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
entry=("$here/split99.py" "$C")
case "$action" in
    plan) exec python3 -B "${entry[@]}" ;;
    audit) exec python3 -B "$here/split99.py" "$C" "$path" --pin "$pin" ;;
esac
root=${QWEN_RUN_EVIDENCE:?missing MAIN evidence}
test -d "$root"
test "${ASCEND_RT_VISIBLE_DEVICES:-}" = 0,1,2,3
test -x "$path"
config=$(dirname "$path")/rootfs/usr/local/python3.12.16/lib/python3.12/site-packages/torch_npu/npu/npu_config.py
echo "54d996c86df2814b13c65ce45baaccab7c2368044bf423866e573013a0993087  $config" |sha256sum --quiet -c -
export HCCL_DETERMINISTIC=true TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
vendor=$(dirname "$path")/rootfs/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
test -d "$vendor/op_impl"
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
mkdir -m 700 "$root/results"
exec "$path" -B -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 --max-restarts=0 \
    "${entry[@]}" --out "$root/results" --pin "$pin"
