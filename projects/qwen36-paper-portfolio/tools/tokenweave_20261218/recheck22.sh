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
      na|nb)
        cd "$D/tw19wd";closed "$tag"
        echo '6c6092192a9e18ea58baca303d7c50e17dce6cadf69fb80a58f00eea066cab51  first22.py'|sha256sum --quiet -c -
        arm=(Aobs)
        if [[ "$arg" = nb ]]; then arm=(Bobs --control "$R"/tw22-na.*);fi
        replay python3 -B first22.py audit "${arm[@]}" "${opts[@]}" --owner "$owner" |cmp - "$tag-audit.json"
        sha256sum "$tag-audit.json" ;;
      fa-cache|na-cache|nb-cache)
        cd "$D/tw19wd"
        closed tw22-fa
        extra=()
        if [[ "$arg" = na-cache ]];then extra=(--other "$R"/tw22-na.*);fi
        if [[ "$arg" = nb-cache ]];then extra=(--other "$R"/tw22-nb.* --other-role Bobs);fi
        echo 'a438803075e9e4c3589fc16ed5baba588735a741ba4ee4c260e0ce7ff5ac4919  apc22.py'|sha256sum --quiet -c -
        (rc=0; python3 -B apc22.py "${opts[@]}" --owner "$owner" "${extra[@]}" || rc=$?; [[ "$rc" = 2 ]]) |cmp - "$tag.json"
        sha256sum "$tag.json" ;;
      strict)
        cd "$D/tw22route"
        stages=("$R/$tag".*); [[ ${#stages[@]} = 1 ]]
        owner=${stages[0]}
        list="$PWD/$(basename "$owner").evidence"
        (cd "$owner";grep -Eqx '[02]' exit_code;sha256sum --quiet -c SHA256SUMS
         sha256sum --quiet -c "$list";find . -type f -print0 |LC_ALL=C sort -z|xargs -0 sha256sum |cmp - "$list")
        python3 -B strict22.py "$C" |cmp - "$tag-plan.json"
        (rc=0; python3 -B strict22.py "$C" "$owner/results" || rc=$?; [[ "$rc" = "$(cat "$owner/exit_code")" ]]) |cmp - "$tag-audit.json"
        cmp "$tag-audit.json" "$owner/results/verdict.json"
        sha256sum "$list" "$tag-audit.json" ;;
      tree)
        cd "$D/tw22route"
        echo '019c54fbce8c840a0914167816c113475b1132d2ff1eebc26a1443c331780ca4  tree22.py'|sha256sum --quiet -c -
        [[ "$(cat "$tag-audit-exit")" = 0 ]]
        OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B tree22.py "$C" "$R/tw22-strict.hxiiyxHy/results" |cmp - "$tag-audit.json"
        sha256sum "$tag-audit.json" ;;
      cross)
        cd "$D/tw22route"
        stages=("$R/$tag".*); [[ ${#stages[@]} = 1 ]]
        owner=${stages[0]}
        list="$PWD/$(basename "$owner").evidence"
        (cd "$owner";grep -qx 1 exit_code;grep -qx 0 results/true.rc;test ! -s results/verdict.json;sha256sum --quiet -c SHA256SUMS
         sha256sum --quiet -c "$list";find . -type f -print0 |LC_ALL=C sort -z|xargs -0 sha256sum |cmp - "$list")
        python3 -B tree_cross22.py "$C" |cmp - "$tag-plan.json"
        echo 'bb5378f8c28f139e36f760784f0f60bdba494afddd8619fc28cfbdcd92f31179  '"$list" |sha256sum --quiet -c -
        [[ "$(cat "$tag-post-exit")" = 2 && "$(cat "$tag-independent-exit")" = 2 ]]
        (rc=0; python3 -B tree_cross22.py "$C" "$owner/results" --pending --pin 5cebd585a1fa34d95ed7fac779046e894afe470a2df899380877b67d9aaa8308 || rc=$?; [[ "$rc" = 2 ]]) |cmp - "$tag-post.json"
        (rc=0; python3 -B tree_cross22_post.py "$C" "$owner" "$tag-post.json" || rc=$?; [[ "$rc" = 2 ]]) |cmp - "$tag-independent.json"
        python3 -B tree_boundary22.py "$C" "$tag-independent.json" |cmp - tw22-boundary.json
        sha256sum "$list" "$tag-post.json" "$tag-independent.json" tw22-boundary.json ;;
      guard)
        cd "$D/tw22paper"
        echo '25a9b5c525ad79b6fc06a065fab19b66e929ec7e39d702f750a9b04cd55d59a6  vtc22_guard.py' |sha256sum --quiet -c -
        v=("$R/tw22-sv64.76g0NFo6" "$D/tw22stack64/tw22-sv64-layout.json")
        m=("$R/tw22-sm64.0LCqYBLo" "$D/tw22stack64/tw22-sm64-coverage.json")
        python3 -B vtc22_guard.py counterfactual "${v[@]}" "${m[@]}" |cmp - tw22-guard-estimate.json
        python3 -B vtc22_guard.py check "${v[@]}" "$D/tw22guard" |cmp - tw22-guard.json
        sha256sum tw22-guard-estimate.json tw22-guard.json ;;
      hold)
        cd "$D/tw22route"
        stages=("$R/$tag".*); [[ ${#stages[@]} = 1 ]]
        owner=${stages[0]}
        list="$PWD/$(basename "$owner").evidence"
        (cd "$owner";grep -Eqx '[02]' exit_code;sha256sum --quiet -c SHA256SUMS
         sha256sum --quiet -c "$list";find . -type f -print0 |LC_ALL=C sort -z|xargs -0 sha256sum |cmp - "$list")
        python3 -B tree_hold22.py "$C" |cmp - "$tag-plan.json"
        (rc=0; python3 -B tree_hold22.py "$C" "$owner/results" || rc=$?; [[ "$rc" = "$(cat "$owner/exit_code")" ]]) |cmp - "$tag-audit.json"
        cmp "$tag-audit.json" "$owner/results/verdict.json"
        sha256sum "$list" "$tag-audit.json" ;;
      nr|ns)
        cd "$D/tw19wd";closed "$tag"
        echo 'd17cc3d53603d97d7525db689229026b8604763c5d073fdb11abc9395ef21955  natural22.py'|sha256sum --quiet -c -
        source_args=(--free-role Bobs --source "$R"/tw22-nb.*)
        if [[ "$arg" = ns ]]; then source_args=(--free-role Aobs --source "$R"/tw22-na.*);fi
        python3 -B natural22.py plan "${opts[@]}" "${source_args[@]}" |cmp - "$tag-plan.json"
        replay python3 -B natural22.py audit "${opts[@]}" "${source_args[@]}" --owner "$owner" |cmp - "$tag-audit.json"
        sha256sum "$tag-audit.json" ;;
      prefix)
        cd "$D/tw19wd"
        python3 -B prefix22.py "${opts[@]}" --a "$R"/tw22-na.* --b "$R"/tw22-nb.* --report tw22-nb-audit.json |cmp - tw22-prefix.json
        sha256sum tw22-prefix.json ;;
      layout)
        cd "$D/tw19wd"
        python3 -B layout22.py "${opts[@]}" --a "$R"/tw22-na.* --b "$R"/tw22-nb.* --report tw22-nb-audit.json |cmp - tw22-layout.json
        sha256sum tw22-layout.json ;;
      vv32|vm32|pv32|pm32)
        case "$arg" in
            v*) lane=vtc ;;
            p*) lane=alt ;;
        esac
        cd "$D/tw22$lane"
        closed "$tag"
        python3 -B "$D/tw22paper/${lane}22_deploy.py" check "$D/tw21tl" "$PWD" |cmp - "$D/tw22paper/${lane}22-plan.json"
        python3 -B audit_live.py "$owner" "$tag.json" |cmp - "$tag-audit.json"
        sha256sum "$tag.json" "$tag-audit.json"
        if [[ "$lane" = vtc ]]; then
            python3 -B vtc22_audit.py "$owner" "$tag-audit.json" |cmp - "$tag-extra.json"
            python3 -B "$D/tw22paper/vtc22_coverage.py" "$owner" "$tag-audit.json" "$tag-extra.json" |cmp - "$tag-coverage.json"
            sha256sum "$tag-extra.json" "$tag-coverage.json"
        elif [[ "$arg" = pv32 ]]; then
            python3 -B "$D/tw22paper/alt22_deploy.py" proof "$D/tw21tl" "$PWD" --owner "$owner" |cmp - "$tag-extra.json"
            sha256sum "$tag-extra.json"
        fi ;;
      rv32|rm32)
        cd "$D/tw22v2";closed "$tag"
        python3 -B "$D/tw22paper/vtc22b_deploy.py" check "$D/tw21tl" "$PWD" |cmp - "$D/tw22paper/vtc22b-plan.json"
        python3 -B audit_live.py "$owner" "$tag.json" |cmp - "$tag-audit.json"
        python3 -B vtc22_audit.py "$owner" "$tag-audit.json" |cmp - "$tag-extra.json"
        python3 -B "$D/tw22paper/vtc22b_coverage.py" "$owner" "$tag-audit.json" "$tag-extra.json" |cmp - "$tag-coverage.json"
        sha256sum "$tag.json" "$tag-audit.json" "$tag-extra.json" "$tag-coverage.json" ;;
      sv32|sm32)
        cd "$D/tw22stack";closed "$tag"
        python3 -B "$D/tw22paper/stack22.py" check "$D/tw21tl" "$PWD" |cmp - "$D/tw22paper/stack22-plan.json"
        python3 -B audit_live.py "$owner" "$tag.json" |cmp - "$tag-audit.json"
        python3 -B vtc22_audit.py "$owner" "$tag-audit.json" |cmp - "$tag-extra.json"
        python3 -B "$D/tw22paper/stack22_coverage.py" "$owner" "$tag-audit.json" "$tag-extra.json" |cmp - "$tag-coverage.json"
        if [[ "$arg" = sv32 ]]; then
            python3 -B "$D/tw22paper/stack22.py" proof "$D/tw21tl" "$PWD" --owner "$owner" |cmp - "$tag-input.json"
            sha256sum "$tag-input.json"
        fi
        sha256sum "$tag.json" "$tag-audit.json" "$tag-extra.json" "$tag-coverage.json" ;;
      vv32-zero)
        cd "$D/tw22vtc";tag=tw22-vv32;closed "$tag"
        python3 -B "$D/tw22paper/vtc22_deploy.py" check "$D/tw21tl" "$PWD" |cmp - "$D/tw22paper/vtc22-plan.json"
        python3 -B audit_live.py "$owner" "$tag.json" |cmp - "$tag-audit.json"
        (rc=0; python3 -B vtc22_audit.py "$owner" "$tag-audit.json" || rc=$?; [[ "$rc" = 2 ]]) |cmp - "$tag-extra.json"
        python3 -B - "$tag-extra.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
assert d["mode"]=="verify" and d["steps"]>0 and d["direct_calls"]==d["verified_calls"]==0
assert sum(d["fallback_per_rank"].values())==48*d["steps"]
PY
        sha256sum "$tag.json" "$tag-audit.json" "$tag-extra.json" ;;
      pv64|pm64)
        cd "$D/tw22alt";closed "$tag"
        python3 -B "$D/tw22paper/alt22_deploy.py" check "$D/tw21tl" "$PWD" |cmp - "$D/tw22paper/alt22-plan.json"
        common=("${opts[@]}" --lists "$PWD")
        if [[ "$arg" = pv64 ]];then
            entry=(python3 -B "$D/tw21paper/q64_budget21.py")
            args=(--deploy "$PWD" --manifest-sha256 8b868c02348c3b11c73c0f23a90ad252e7f132e0cb7b7fb6e851201d28fed24c --mode verify "${common[@]}")
            python3 -B "$D/tw22paper/alt22_deploy.py" proof "$D/tw21tl" "$PWD" --owner "$owner" |cmp - "$tag-extra.json"
            sha256sum "$tag-extra.json"
        else
            entry=(python3 -B "$PWD/q64_live.py")
            args=(--mode measure "${common[@]}" --verified "$R"/tw22-pv64.*)
        fi
        "${entry[@]}" plan "${args[@]}" |cmp - "$tag-plan.json"
        (rc=0; "${entry[@]}" audit "${args[@]}" --owner "$owner" || rc=$?
          [[ "$rc" = 0 || "$rc" = 2 ]]
          [[ "$rc" = "$(cat "$tag-http-exit")" ]]) |cmp - "$tag.json"
        sha256sum "$tag.json" ;;
      sv64|sm64)
        cd "$D/tw22stack64";closed "$tag"
        python3 -B "$D/tw22paper/stack64_deploy22.py" check "$D/tw21tl" "$PWD" |cmp - "$D/tw22paper/stack64-plan.json"
        common=("${opts[@]}" --lists "$PWD")
        if [[ "$arg" = sv64 ]];then
            entry=(python3 -B "$D/tw22paper/stack64_budget22.py")
            args=(--deploy "$PWD" --manifest-sha256 bc29b8d5f1f6aa7289caff9b97c73b444a6da08bb077d601f4cdee16c6332873 --mode verify "${common[@]}")
            python3 -B "$D/tw22paper/stack64_deploy22.py" proof "$D/tw21tl" "$PWD" --owner "$owner" |cmp - "$tag-extra.json"
            sha256sum "$tag-extra.json"
        else
            entry=(python3 -B "$PWD/q64_live.py")
            args=(--mode measure "${common[@]}" --verified "$R"/tw22-sv64.*)
        fi
        "${entry[@]}" plan "${args[@]}" |cmp - "$tag-plan.json"
        (rc=0; "${entry[@]}" audit "${args[@]}" --owner "$owner" || rc=$?
          [[ "$rc" = 0 || "$rc" = 2 ]]
          [[ "$rc" = "$(cat "$tag-http-exit")" ]]) |cmp - "$tag.json"
        python3 -B "$D/tw22paper/stack64_coverage22.py" projection "$owner" "$tag.json" |cmp - "$tag-projection.json"
        python3 -B vtc22_audit.py "$owner" "$tag-projection.json" |cmp - "$tag-vtc.json"
        if [[ "$arg" = sv64 ]]; then
            [[ -f "$tag-coverage.json" && ! -s "$tag-coverage.json" && "$(cat "$tag-coverage-exit")" = 1 ]]
            if reason=$(python3 -B "$D/tw22paper/stack64_coverage22.py" "$owner" "$tag.json" "$tag-vtc.json" 2>&1);then exit 1;fi
            [[ "$reason" = *"no index proof"* ]]
            python3 -B "$D/tw22paper/stack_layout22.py" "$owner" "$tag.json" "$tag-vtc.json" |cmp - "$tag-layout.json"
            sha256sum "$tag-layout.json"
        else
            (rc=0; python3 -B "$D/tw22paper/stack_layout22.py" "$owner" "$tag.json" "$tag-vtc.json" || rc=$?
              [[ "$rc" = 0 || "$rc" = 2 ]]
              [[ "$rc" = "$(cat "$tag-coverage-exit")" ]]) |cmp - "$tag-coverage.json"
            sha256sum "$tag-coverage.json"
        fi
        sha256sum "$tag.json" "$tag-projection.json" "$tag-vtc.json" ;;
      so32|so64)
        cd "$D/tw19wd";closed "$tag"
        if [[ "$arg" = so32 ]]; then
            args=(stack_order22.py 32768 --helpers "$D/pressure02")
        else
            args=(stack_order64b22.py 65536 "${opts[@]}")
        fi
        python3 -B "${args[0]}" plan "${args[@]:1}" |cmp - "$tag-plan.json"
        replay python3 -B "${args[0]}" audit "${args[@]:1}" --owner "$owner" |cmp - "$tag-audit.json"
        sha256sum "$tag-audit.json" ;;
      qo)
        cd "$D/tw22paper";closed "$tag"
        python3 -B qout22.py "$C" |cmp - "$tag-plan.json"
        python3 -B qout22.py "$C" "$owner/results" |cmp - "$tag-audit.json"
        sha256sum "$tag-audit.json" ;;
      edge)
        cd "$D/tw22paper";closed "$tag"
        python3 -B alt22_replay.py "$C" |cmp - "$tag-plan.json"
        python3 -B alt22_replay.py "$C" "$owner/results" |cmp - "$tag-audit.json"
        sha256sum "$tag-audit.json" ;;
      *) echo "unknown receipt $arg" >&2;exit 64 ;;
    esac
done
