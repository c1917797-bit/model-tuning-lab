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

http() {
    local rc=0
    "$@" || rc=$?
    [[ "$rc" = 0 || "$rc" = 2 ]]
    [[ "$rc" = "$(cat "$tag-http-exit")" ]]
}
coverage() {
    local rc=0
    "$@" || rc=$?
    [[ "$rc" = 0 || "$rc" = 2 ]]
    [[ "$rc" = "$(cat "$tag-coverage-exit")" ]]
}
for arg in "$@"; do
    tag="tw23-$arg"
    case "$arg" in
      gv|gm)
        cd "$D/tw23guard64";closed "$tag"
        python3 -B "$D/tw22paper/guard23_deploy.py" check "$D/tw22stack64" "$D/tw22guard" "$D/tw23guard64" |cmp - "$D/tw22paper/guard23-plan.json"
        echo "8730495af68be76e51d25af45156876e48ef7587d58e8193782782c2860b644c  LEAN_VARIANT.json"|sha256sum --quiet -c -
        common=("${opts[@]}" --lists "$PWD")
        if [[ "$arg" = gv ]];then
            entry=(python3 -B "$D/tw22paper/stack64_budget22.py")
            args=(--deploy "$PWD" --manifest-sha256 8730495af68be76e51d25af45156876e48ef7587d58e8193782782c2860b644c --mode verify "${common[@]}")
            python3 -B "$D/tw22paper/guard23_deploy.py" proof "$D/tw22stack64" "$D/tw22guard" "$D/tw23guard64" --owner "$owner" |cmp - "$tag-extra.json"
            sha256sum "$tag-extra.json"
        else
            entry=(python3 -B "$PWD/q64_live.py")
            args=(--mode measure "${common[@]}" --verified "$R"/tw23-gv.*)
        fi
        "${entry[@]}" plan "${args[@]}" |cmp - "$tag-plan.json"
        http "${entry[@]}" audit "${args[@]}" --owner "$owner" |cmp - "$tag.json"
        python3 -B "$D/tw22paper/guard23_coverage.py" projection "$owner" "$tag.json" |cmp - "$tag-projection.json"
        python3 -B vtc22_audit.py "$owner" "$tag-projection.json" |cmp - "$tag-vtc.json"
        coverage python3 -B "$D/tw22paper/guard23_coverage.py" "$owner" "$tag.json" "$tag-vtc.json" |cmp - "$tag-coverage.json"
        sha256sum "$tag.json" "$tag-projection.json" "$tag-vtc.json" "$tag-coverage.json" ;;
      pa|pb)
        cd "$D/tw19wd";closed "$tag"
        if [[ "$arg" = pa ]];then arm=(Aobs);else arm=(Bobs --control "$R"/tw23-pa.*);fi
        python3 -B "$PWD/probe23.py" plan "${arm[@]}" "${opts[@]}" |cmp - "$tag-plan.json"
        replay python3 -B "$PWD/probe23.py" audit "${arm[@]}" "${opts[@]}" --owner "$owner" |cmp - "$tag-audit.json"
        sha256sum "$tag-plan.json" "$tag-audit.json" ;;
      tree)
        cd "$D/tw19wd"
        python3 -B tree_path23.py --helpers "$D/pressure02" --frozen "$D/natural-q64.QArrOr70/private/frozen.json" --control "$R"/tw23-pa.* --candidate "$R"/tw23-pb.* --report tw23-pb-audit.json|cmp - tw23-tree-path.json
        sha256sum tw23-tree-path.json ;;
      triangle)
        cd "$D/tw19wd"
        python3 -B triangle23.py --helpers "$D/pressure02" --frozen "$D/natural-q64.QArrOr70/private/frozen.json" --control "$R"/tw23-pa.* --candidate "$R"/tw23-pb.* --replay "$R"/tw23-ra.retry1.* --report tw23-pb-audit.json --replay-report tw23-ra.retry1-audit.json |cmp - tw23-triangle.json
        sha256sum tw23-triangle.json ;;
      chunks)
        cd "$D/tw19wd"
        python3 -B chunks23.py --helpers "$D/pressure02" --frozen "$D/natural-q64.QArrOr70/private/frozen.json" --control "$R"/tw23-pa.* --candidate "$R"/tw23-pb.* --replay "$R"/tw23-ra.retry1.* --report tw23-pb-audit.json --replay-report tw23-ra.retry1-audit.json |cmp - tw23-chunks.json
        sha256sum tw23-chunks.json ;;
      ra)
        tag=tw23-ra.retry1
        cmp "$D/tw19wd/$tag-plan.json" "$D/tw19wd/tw23-ra-plan.json"
        cd "$D/tw19wd";closed "$tag"
        args=("${opts[@]}" --source "$R"/tw23-pb.*)
        python3 -B "$PWD/replay23.py" plan "${args[@]}" |cmp - "$tag-plan.json"
        replay python3 -B "$PWD/replay23.py" audit "${args[@]}" --owner "$owner" |cmp - "$tag-audit.json"
        sha256sum "$tag-plan.json" "$tag-audit.json" ;;
      controls)
        cd "$D/tw19wd"
        python3 -B prefix23.py "${opts[@]}" |cmp - tw23-controls.json
        sha256sum tw23-controls.json ;;
      go)
        cd "$D/tw19wd";closed "$tag"
        args=("${opts[@]}")
        python3 -B "$PWD/guard_order23.py" plan "${args[@]}" |cmp - "$tag-plan.json"
        replay python3 -B "$PWD/guard_order23.py" audit "${args[@]}" --owner "$owner" |cmp - "$tag-audit.json"
        sha256sum "$tag-plan.json" "$tag-audit.json" ;;
      can)
        cd "$D/tw22paper"
        python3 -B "$D/tw22paper/guard23_canary.py" plan --deploy "$D/tw23guard64" --manifest-sha256 8730495af68be76e51d25af45156876e48ef7587d58e8193782782c2860b644c --module-sha256 6d0f6a53b28918d5c0804369dfc947c5c854e3a8e401683d3b3ce33bb5a0188c |cmp - tw23-can-plan.json
        runs=("$R"/tw23-can.physical-2.*)
        [[ ${#runs[@]} = 1 && -d "${runs[0]}" ]]
        owner=${runs[0]}
        (cd "$owner";grep -qx 0 exit_code;sha256sum --quiet -c SHA256SUMS)
        python3 -B - "$owner" <<'PY'
import json,sys
from pathlib import Path
path=Path(sys.argv[1])
plan=json.loads(Path("tw23-can-plan.json").read_bytes())
receipt=json.loads((path/"stdout.log").read_bytes())
mapping=json.loads((path/"physical-mapping.json").read_bytes())
assert mapping=={"logical":0,"physical":2,"visible_count":1}
assert receipt["physical"]==2 and receipt["logical"]==0 and receipt["mechanism_passed"] is True
assert plan["device_execution"] is False
assert all(receipt[k]==v for k,v in dict(plan,device_execution=True).items())
assert receipt["device_execution"] is True and set(receipt["cases"])=={"verify","measure"}
for arm,rows in receipt["cases"].items():
    assert len(rows)==3
    for i,rec in enumerate(rows):
        n=48 if i!=1 else 0
        assert rec==dict(step=i+1,shape=plan["order"][i],direct=n,
                         fallback={} if n else {"unverified_shape":48},
                         guard_checks=n if arm=="verify" else 0,independent_checks=48,
                         readbacks=1,padding_rows=7)
PY
        sha256sum tw23-can-plan.json "$owner"/{stdout.log,SHA256SUMS} ;;
      xy)
        cd "$D/tw23xy";closed "$tag"
        pin=6b8e6459b23a945b988f43ddb8240e222fa69ddcddb96cc53bd15ac8b72a0759
        python3 -B xy23.py "$C" |cmp - plan.json
        python3 -B xy23.py "$C" "$owner/results" --pin "$pin" |cmp - "$tag-audit.json"
        sha256sum plan.json "$tag-audit.json" ;;
      sv|sm)
        cd "$D/tw23split32";closed "$tag"
        python3 -B "$D/tw22paper/split23_deploy.py" check "$D/tw22stack" "$D/tw23split32" |cmp - "$D/tw22paper/split23-plan.json"
        cmp "$D/tw23split_module/vtc22.py" "$D/tw23split32/vtc22.py"
        echo "bcb10b72c5a113d6f58052023abc335f59191c25b33021325df32d54c157e0b3  $D/tw23split32/LEAN_VARIANT.json"|sha256sum --quiet -c -
        extra=()
        if [[ "$arg" = sv ]];then
            mode=verify
            python3 -B "$D/tw22paper/split23_deploy.py" proof "$D/tw22stack" "$D/tw23split32" --owner "$owner" |cmp - "$tag-input.json"
            sha256sum "$tag-input.json"
        else
            mode=measure
            extra=(--verified "$R"/tw23-sv.* --verify-report tw23-sv-audit.json --verify-vtc tw23-sv-extra.json)
        fi
        python3 -B "$PWD/mp_run.py" plan "$D/pressure02" "$PWD/$mode.json"|cmp - "$tag-plan.json"
        http python3 -B audit_mix.py "$D/pressure02" "$mode.json" "$owner" |cmp - "$tag.json"
        python3 -B audit_live.py "$owner" "$tag.json" |cmp - "$tag-audit.json"
        python3 -B vtc22_audit.py "$owner" "$tag-audit.json" |cmp - "$tag-extra.json"
        coverage python3 -B "$D/tw22paper/split23_coverage.py" "$owner" "$tag-audit.json" "$tag-extra.json" "${extra[@]}" |cmp - "$tag-coverage.json"
        sha256sum "$tag.json" "$tag-audit.json" "$tag-extra.json" "$tag-coverage.json" ;;
      *) echo "unknown stage $arg" >&2; exit 64 ;;
    esac
done
