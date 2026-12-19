#!/usr/bin/env bash
# Use only the local authorized receipts. Never run a model or export raw files.
set -euo pipefail
D=${D:?directory containing tw19altlive}
D=$(realpath "$D")
R=$(dirname "$D")
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
C="$R/q38tw-frame03.RBT4Om1Z/candidate"
io_or_diff() {
    local rc=0
    "$@" || rc=$?
    [[ "$rc" = 0 || "$rc" = 2 ]]
}
closed() {
    local tag=$1 matches=("$R/$1".*)
    [[ ${#matches[@]} -eq 1 && -d "${matches[0]}" ]]
    owner=${matches[0]}
    list="$PWD/$(basename "$owner").evidence"
    (cd "$owner"; grep -qx 0 exit_code; sha256sum --quiet -c SHA256SUMS
     sha256sum --quiet -c "$list"; find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | cmp - "$list")
    printf '%s %s\n' "$tag" "$(basename "$owner")"
    sha256sum "$list"
}
for what in "$@"; do
  case "$what" in
    pre)
      cd "$D/tw19wd"
      python3 -B free21_witness.py --helpers "$D/pressure02" |cmp - tw21-first-pre.json
      python3 -B sched21.py --helpers "$D/pressure02" --detail |cmp - tw21-sched-pre2.json
      sha256sum tw21-first-pre.json tw21-sched-pre2.json ;;
    q|tail|tri)
      cd "$D/tw21paper"
      tag="tw21-$what"
      closed "$tag"
      replay=paper21_replay.py
      if [[ "$what" = tail ]];then replay=tail21_replay.py;fi
      if [[ "$what" = tri ]];then replay=tri21_replay.py;fi
      python3 -B "$replay" "$C" "$owner/results" |cmp - "$tag-audit.json"
      sha256sum "$tag-audit.json" ;;
    free)
      cd "$D/tw19wd"
      closed tw21-free
      ctrl=(--helpers "$D/pressure02" --owner "$owner")
      io_or_diff python3 -B free21.py audit "${ctrl[@]}" |cmp - tw21-free-audit.json
      sha256sum tw21-free-audit.json ;;
    score)
      cd "$D/tw19wd"
      closed tw21-free
      verify_score() {
        local rc=0
        python3 -B score21.py "$D/pressure02" "$owner" "${WORKSPACE:?runtime source root}" tw21-free-audit.json || rc=$?
        [[ "$rc" = 2 ]]
      }
      verify_score |cmp - tw21-score2.json
      sha256sum tw21-score2.json ;;
    time)
      cd "$D/tw21time"
      closed tw21-time
      python3 -B timing21_audit.py "$owner" tw21-time-io.json |cmp - tw21-time-audit.json
      sha256sum tw21-time-io.json tw21-time-audit.json ;;
    gv32|gm32)
      cd "$D/tw21gdn"
      tag=tw21-$what
      closed "$tag"
      python3 -B audit_live.py "$owner" "$tag.json" |cmp - "$tag-audit.json"
      sha256sum "$tag.json" "$tag-audit.json"
      if [[ "$what" = gm32 ]];then
        io_or_diff python3 -B gdn21_audit.py tw21-gv32-audit.json tw21-gm32-audit.json |cmp - tw21-gm32-coverage.json
        sha256sum tw21-gm32-coverage.json
      fi ;;
    mask)
      cd "$D/tw19wd"
      closed tw21-mask
      io_or_diff python3 -B mask21.py audit --helpers "$D/pressure02" --workspace "${WORKSPACE:?runtime source root}" --owner "$owner" |cmp - tw21-mask-audit.json
      sha256sum tw21-mask-audit.json ;;
    tv32|tm32)
      cd "$D/tw21tl"
      tag=tw21-$what
      closed "$tag"
      python3 -B audit_live.py "$owner" "$tag.json" |cmp - "$tag-audit.json"
      sha256sum "$tag.json" "$tag-audit.json" ;;
    tv64|tm64)
      cd "$D/tw21tl"
      tag=tw21-$what
      closed "$tag"
      common=(--helpers "$D/pressure02" --frozen "$D/natural-q64.QArrOr70/private/frozen.json" --lists "$PWD")
      if [[ "$what" = tv64 ]];then
        io_or_diff python3 -B "$D/tw21paper/q64_budget21.py" audit --deploy "$PWD" --manifest-sha256 5a09b4ec6b2abe04f1addeb5686308a9ad4c10c3f3391a5baafa4fb2a044901d --mode verify "${common[@]}" --owner "$owner" |cmp - "$tag.json"
      else
        io_or_diff python3 -B q64_live.py audit --mode measure "${common[@]}" --verified "$R"/tw21-tv64.* --owner "$owner" |cmp - "$tag.json"
      fi
      sha256sum "$tag.json" ;;
    initial)
      cd "$D/tw19wd"
      python3 -B initial21.py "$PWD" |cmp - tw21-initial.json
      sha256sum tw21-initial.json ;;
    period)
      cd "$D/tw19wd"
      python3 -B period21.py "$R" --mask tw21-mask.4ReMzm45 --tri64 tw21-tv64.0fPp4vaU tw21-tm64.Vwju6asK |cmp - tw21-period.json
      sha256sum tw21-period.json ;;
    windows)
      cd "$D/tw19wd"
      python3 -B window21.py --helpers "$D/pressure02" --workspace "${WORKSPACE:?runtime source root}" --mask-sha a96ca55abe12ea672afb67aa124e95e6dd0d30406fa2f3d610e103add6b3677f --detail |cmp - tw21-window.json
      sha256sum tw21-window.json ;;
    stable)
      cd "$D/tw19wd"
      python3 -B invariance21.py "$D/pressure02" |cmp - tw21-invariance2.json
      sha256sum tw21-invariance2.json ;;
    fan1|fan2)
      cd "$D/tw19wd"
      tag=tw21-$what
      closed "$tag"
      python3 -B fan21.py audit --helpers "$D/pressure02" --owner "$owner" |cmp - "$tag-audit.json"
      sha256sum "$tag-audit.json"
      if [[ "$what" = fan2 ]];then
        io_or_diff python3 -B fan21.py audit --helpers "$D/pressure02" --owner "$R"/tw21-fan1.* --other "$owner" |cmp - tw21-fan-pair.json
        sha256sum tw21-fan-pair.json
      fi ;;
    *) echo "unknown receipt $what" >&2; exit 64 ;;
  esac
done
