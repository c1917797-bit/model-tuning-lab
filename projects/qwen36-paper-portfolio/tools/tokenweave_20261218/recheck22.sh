#!/usr/bin/env bash
# Read-only. D points at the authorized evidence workspace on yyp.
set -euo pipefail
D=$(realpath "${D:?directory holding tw19wd and tw22paper}")
R=$(dirname "$D")
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
C="$R/q38tw-frame03.RBT4Om1Z/candidate"
opts=(--helpers "$D/pressure02" --frozen "$D/natural-q64.QArrOr70/private/frozen.json")
closed() {
    local tag=$1 stages=("$R/$1".*)
    [[ ${#stages[@]} = 1 && -d "${stages[0]}" ]]
    owner=${stages[0]}
    list="$PWD/$(basename "$owner").evidence"
    (cd "$owner";grep -qx 0 exit_code;sha256sum --quiet -c SHA256SUMS
     sha256sum --quiet -c "$list";find . -type f -print0 |LC_ALL=C sort -z|xargs -0 sha256sum |cmp - "$list")
    sha256sum "$list"
}
replay() {
    local rc=0
    "$@" || rc=$?
    [[ "$rc" = 0 || "$rc" = 2 ]]
    [[ "$rc" = "$(cat "$tag-audit-exit")" ]]
}
for arg in "$@"; do
    tag="tw22-$arg"
    case "$arg" in
      w64)
        cd "$D/tw19wd";closed "$tag"
        echo '4bb4b849ae747ca132561768ad90a9195f68aeeb1a9239cf932ee6c4d90e907e  wave22.py'|sha256sum --quiet -c -
        replay python3 -B wave22.py audit "${opts[@]}" --owner "$owner" |cmp - "$tag-audit.json"
        python3 -B - "$tag-audit.json" <<'PY'
import sys,json
d=json.load(open(sys.argv[1]))
a=d["comparison"]
assert a["warm_exact"]==2
print(dict(measured_exact=a["measured_exact"],same_layout=a["same_sampler_layout"],
           ordered_only=True,coverage=d["prior_shape_coverage_complete"]))
PY
        sha256sum "$tag-audit.json" ;;
      fa|fb)
        cd "$D/tw19wd";closed "$tag"
        echo '6c6092192a9e18ea58baca303d7c50e17dce6cadf69fb80a58f00eea066cab51  first22.py'|sha256sum --quiet -c -
        arm=(Aobs)
        if [[ "$arg" = fb ]]; then arm=(Bobs --control "$R"/tw22-fa.*);fi
        replay python3 -B first22.py audit "${arm[@]}" "${opts[@]}" --owner "$owner" |cmp - "$tag-audit.json"
        sha256sum "$tag-audit.json" ;;
      edge)
        cd "$D/tw22paper";closed "$tag"
        python3 -B alt22_replay.py "$C" |cmp - "$tag-plan.json"
        python3 -B alt22_replay.py "$C" "$owner/results" |cmp - "$tag-audit.json"
        sha256sum "$tag-audit.json" ;;
      *) echo "unknown receipt $arg" >&2;exit 64 ;;
    esac
done
