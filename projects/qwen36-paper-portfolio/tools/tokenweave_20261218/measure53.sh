#!/usr/bin/env bash
# S50 ordered comparison is required. Reuse the frozen A and run only a diagnostic B.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
Y=$PWD
D=$(realpath "${D:?}")
r=$(dirname "$D")
W="$D/tw38-oracle.PYEzbwtI"
S="$W/site"
H="$D/tw41-cache.7FXX4Eoi"
N="$D/tw52-lse.b6NwYFJg"
J="$D/tw50-pool.BbVXhHoA"
P="$D/tw47-proof.a1Rl7FRR/proof50.CyTXiiKi"
[[ $(dirname "$Y") == "$D" && "$#" == 1 && "$1" =~ ^tw53-m[0-9]+$ ]]
tag=$1
: "${ADMIT:?require MAIN}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
sha256sum --quiet -c launch.sha256
mkdir relay_measure
printf '%s %s\n' "$$" "$(awk '{print $22}' "/proc/$$/stat")" > relay_measure/identity
exec >relay_measure/log 2>&1
trap 'rc=$?;date -u;echo "$rc" > relay_measure/exit' EXIT
verify_main() {
    echo "58d9b7e0f927a409ac5b12d5b5c6e233b68294adaa60cd0076bf963e8c2a1596  $ADMIT"|sha256sum --quiet -c -
}
verify_main
until_utc=$(python3 -B - "$r" <<'PY'
import os,sys,pathlib,json,hashlib,time
from datetime import datetime
scope=pathlib.Path(sys.argv[1])
w=json.loads((scope/"YYP_LEASE_CONFIG.json").read_bytes())["window"]
data=pathlib.Path(w["path"]).read_bytes()
x=json.loads(data)
if not (hashlib.sha256(data).hexdigest()==w["sha256"]
        and x["physical_npu"]==[2,3,4,5] and x["uid"]==os.getuid()
        and x["boot_id"]==pathlib.Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        and datetime.fromisoformat(x["utc_start"]).timestamp()<=time.time()):
    raise SystemExit("lease drift")
print(int(min(time.time()+18100,datetime.fromisoformat(x["utc_stop"]).timestamp()-180,
              time.time()+x["boottime_stop_seconds"]-time.clock_gettime(time.CLOCK_BOOTTIME)-180)))
PY
)


entry=(python3 -B "$S/q64_live.py")
args=(--mode measure --helpers "$D/pressure02" --frozen "$D/natural-q64.QArrOr70/private/frozen.json" --lists "$Y" --verified "$r/tw38-lv.auRzbUnF")
observer=(env PYTHONPATH="$W:$D/tw22paper" python3 -B "$Y/measure41.py")
check_proofs() {
    echo "1d152503da4c049b3880726c9b011c3a28e5ff9cbaf70998e26967bd04f51b83  $P/launch.sha256" |sha256sum --quiet -c -
    echo "976c1a24e7b67de868d25c7b6c99d921839041a18c0d5878a6926963ed3620ff  $N/launch.sha256" |sha256sum --quiet -c -
    echo "03e92b9acdbcd1422e1abbf2d66eb6944d4275e2b654f718c67a483a6cb19177  $J/launch.sha256" |sha256sum --quiet -c -
    for directory in "$P" "$J" "$N" "$Y";do (cd "$directory";sha256sum --quiet -c launch.sha256);done
    test "$(cat "$N/relay52/identity")" = '2129201 702404486'
    test "$(cat "$P/review50/identity")" = '2127360 702373399'
}
check_proofs
date -u
echo 'waiting for the independent S50 reconstruction'
while [[ ! -s "$P/review50/exit" ]];do
    (( $(date +%s)+2560<until_utc )) || exit 75
    sleep 12
done
if ! grep -qx 0 "$P/review50/exit";then
    echo 'S50 failed, no model timing'
    exit 2
fi
echo 'requiring S50, original S41 B and frozen S38 timing inputs'
check_proofs
gate=(env PYTHONPATH="$P" python3 -B "$Y/measure_gate53.py" "$H" "$J" "$P" "$Y")
"${gate[@]}" > gate.json
sha256sum gate.json
echo 'waiting for the independent Q32 diagnosis to release MAIN'
while [[ ! -s "$N/relay52/exit" ]];do
    (( $(date +%s)+2560<until_utc )) || exit 75
    sleep 12
done
grep -Eq '^[0-9]+$' "$N/relay52/exit"
ready=$(( $(stat -c %Y "$N/relay52/exit") + 310 ))
echo "TP4 no earlier than $ready"
check_proofs
(cd "$S"; "${entry[@]}" plan "${args[@]}") | cmp - plan.json
"${gate[@]}" | cmp - gate.json
rc=0
"${observer[@]}" prior "$W" > prior.json || rc=$?
test "$rc" = 2
cmp prior.json initial-prior.json
while true;do
    ! compgen -G "$r/$tag.*" || exit 74
    now=$(date +%s)
    ((now+2130<until_utc)) || exit 75
    if ((now<ready)) || [[ -e "$r/.main-state/tp4.json" ]];then sleep 6;continue;fi
    if ! info=$(timeout 20s npu-smi info) || [[ $(grep -Ec 'No running processes found in NPU [2345][[:space:]]' <<<"$info") != 4 ]];then
        sleep 6
        continue
    fi
    verify_main
    sha256sum --quiet -c launch.sha256
    date -u
    rc=0
    (cd "$S";python3 -B "$ADMIT" --config "$r/YYP_LEASE_CONFIG.json" --wait-seconds 120 tp4 "$tag" -- \
        timeout -k 70s 1820s "${entry[@]}" run "${args[@]}") || rc=$?
    if ((rc==0));then break;fi
    if ((rc!=75)) || compgen -G "$r/$tag.*" >/dev/null;then exit "$rc";fi
    sleep 12
done
owners=("$r/$tag".*)
[[ ${#owners[@]} == 1 && -d "${owners[0]}" && ! -L "${owners[0]}" ]]
owner=${owners[0]}
grep -qx 0 "$owner/exit_code"
list="$Y/$(basename "$owner").evidence"
(cd "$owner";sha256sum --quiet -c SHA256SUMS
 find . -type f -print0 |LC_ALL=C sort -z|xargs -0 sha256sum > "$list"
 sha256sum --quiet -c "$list";sha256sum SHA256SUMS)
sha256sum "$list";date -u
rc=0
(cd "$S";"${entry[@]}" audit "${args[@]}" --owner "$owner") > http.json || rc=$?
[[ $rc == 0 || $rc == 2 ]]
echo "$rc" > http-exit
status=0
"${observer[@]}" audit "$W" "$owner" --lists "$Y" --report "$Y/http.json" --reports "$Y/checks" > verdict.json || status=$?
echo "$status" > verdict-exit
sha256sum http.json verdict.json
exit "$status"
