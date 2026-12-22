#!/usr/bin/env bash
# One bounded diagnostic continuation on yyp, after the explicit verify owner.
# Requires W, D and ADMIT from study38.sh and the verified local helper pins.
# This never runs measure, installs packages, or admits work without MAIN.
set -eCuo pipefail
umask 077
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
: "${W:?}" "${D:?}" "${ADMIT:?}"
cd "$W"
test "$(realpath "$W/..")" = "$(realpath "$D")"
r=$(dirname "$D")
owner="$r/tw38-lv.auRzbUnF"
S="$W/site"
tag=tw38-lv
study="$W/runner/study38.sh"
test "$(id -u)" = 2101
test "$(cat /proc/sys/kernel/random/boot_id)" = c8932133-701b-41a3-85ff-80c7036e788c
test "$(cat "$owner/owner.pid")" = 2078018
test "$(awk '{print $22}' "$owner/owner.procstat")" = 701095131
sha256sum --quiet -c - <<'HASH'
c293a681db59ca1526096eb63124bbeeaf59f29c15efeeb2816e529d34ddf232  runner/study38.sh
82a667c244ccdb4c5e8266ba707790cb3e5f2f6ccd1ce3ba98e9463f87ed1983  proof38.py
a0ba51b20e0f04f23ddbe8c3bef58ab970646e6b708452c4603eeb20f09125f0  site/tw38-lv-plan.json
HASH
precheck() {
    bash "$study" plan A | sha256sum | grep -Fx 'a7269a82458e42ee0a1e04f9e4545749724747ab8b6ed0e84e20a3899c574bd1  -'
}
if [[ $1 == plan ]];then
    precheck
    exit 0
fi
proof() {
    PYTHONPATH="$D/tw22paper" python3 -B "$W/proof38.py" "$D/tw26c64" "$S" "$owner" "$S/$tag.json" "$@"
}
verified() {
    local rc=0
    proof || rc=$?
    [[ $rc == 0 || $rc == 2 ]] && grep -qx "$rc" "$S/$tag-http-exit"
}
check_proof() {
    verified | cmp - "$tag-proof.json"
    sha256sum "$tag-proof.json"
}
if [[ $1 == recheck ]];then
    check_proof
    exit 0
fi
[[ $1 == follow ]] || exit 64
# Exclusive start leaves a restart marker on any disconnect. Never queue a
# second copy on gateway timeout. Inspect both start ticks and sealed owners.
mkdir "$W/relay38"
printf '%s %s\n' "$$" "$(awk '{print $22}' "/proc/$$/stat")" > relay38/identity
exec >relay38/log 2>&1
trap 'rc=$?;date -u;echo "$rc" > relay38/exit' EXIT
date -u
precheck
for i in {1..300};do
    [[ -s "$S/$tag-http-exit" ]] && break
    if [[ -s "$owner/exit_code" ]];then
        grep -qx 0 "$owner/exit_code"
        # Allow completion of manifest hashing and wire audit.
        if (( $(date +%s) > $(stat -c %Y "$owner/exit_code") + 240 ));then exit 71;fi
    fi
    sleep 10
done
grep -qx 0 "$owner/exit_code"
grep -Eq '^(0|2)$' "$S/$tag-http-exit"
date -u
rc=0
proof --reports "$W/$tag-reports" > "$tag-proof.json" || rc=$?
echo "$rc" > "$tag-proof-exit"
[[ $rc == 0 || $rc == 2 ]] && grep -qx "$rc" "$S/$tag-http-exit" || exit 72
check_proof
export PROOF_PIN=$(sha256sum "$tag-proof.json"|cut -d' ' -f1)

# The A trace has new fields absent from all earlier A observations.
# A/B are true free admissions. If they differ, R tests B's observed prompt
# order using native forward passes. No token, state or logits are injected.
for phase in A B R;do
    date -u
    echo "start $phase"
    code=0
    bash "$study" run "$phase" || code=$?
    echo "$code" > "relay38/$phase.return"
    if [[ $code != 0 && $code != 2 ]]; then exit "$code";fi
    if [[ $phase == A && $code != 0 ]];then exit "$code";fi
    bash "$study" recheck "$phase"
    echo "checked $phase"
    if [[ $phase == B && $code == 0 ]];then break;fi
done
# No combined success exit is granted for a failed earlier numerical gate.
if [[ $rc == 2 ]] || grep -qx 2 relay38/B.return || [[ $code == 2 ]];then exit 2;fi
