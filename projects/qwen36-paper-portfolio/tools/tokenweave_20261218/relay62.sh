#!/usr/bin/env bash
# S62 B cache diagnostic after S60 native depth reconciliation. Only MAIN obtains a device lease.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
r=$(dirname "${D:?}")
[[ "$#" == 0 ]]
tag=tw62-c1b
S="$D/tw60-state.9idZHFgG"
: "${Q38_S62_ASCEND:?missing installed source}"
J="$PWD"
H="$D/tw50-pool.BbVXhHoA"
N="$D/tw42-free.HZhvNSCt"
P="$D/tw47-proof.a1Rl7FRR"
[[ $(dirname "$J") == "$D" ]]
: "${ADMIT:?require MAIN}" "${PY:?require image python}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
sha256sum --quiet -c launch.sha256
mkdir relay62
printf '%s %s\n' "$$" "$(awk '{print $22}' "/proc/$$/stat")" > relay62/identity
exec >relay62/log 2>&1
trap 'rc=$?;date -u;echo "$rc" > "$J/relay62/exit"' EXIT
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
print(int(min(time.time()+7300,datetime.fromisoformat(x["utc_stop"]).timestamp()-180,
              time.time()+x["boottime_stop_seconds"]-time.clock_gettime(time.CLOCK_BOOTTIME)-180)))
PY
)


date -u
test -x "$PY"
entry=(env PYTHONPATH="$S:$N:$P:$D/tw19wd:$D/tw22paper" python3 -B "$J/state62.py")
args=( "$D/pressure02")
verify_sources(){
    echo "1b54de809382e63cd12907c897ba3fb92443e02631a8869c4574e7cd49f6b90e  $N/launch.sha256" |sha256sum --quiet -c -
    echo "03e92b9acdbcd1422e1abbf2d66eb6944d4275e2b654f718c67a483a6cb19177  $H/launch.sha256" |sha256sum --quiet -c -
    echo "d37222b393d126d39e9e8ab2075c3a9e4086b7a441df6fb4068157aefef490a4  $P/launch.sha256" |sha256sum --quiet -c -
    echo "2d9d5d05f67e8e38e35cfae3879f61030de244ee346e4d52365ed0b93e26a425  $S/launch.sha256" |sha256sum --quiet -c -
    for stage in "$J" "$H" "$P" "$N" "$S";do (cd "$stage";sha256sum --quiet -c launch.sha256);done
}
verify_sources
prev="$D/tw61-issue.Qm1FXqza"
echo "12eb6eb2435fd981e980b397f6b102b8c56e39b8d9d6c17b357c4c585652703a  $prev/launch.sha256" |sha256sum --quiet -c -
read -r pid ticks <"$prev/relay61/identity"
[[ "$pid $ticks" == "2149592 703027243" ]]
while [[ ! -s "$prev/relay61/exit" ]];do
    (( $(date +%s)+2700<until_utc )) || exit 75
    if ! [[ -O /proc/$pid/stat && $(awk '{print $22}' "/proc/$pid/stat") == "$ticks" ]];then
        sleep 3
        test -s "$prev/relay61/exit" || exit 76
        break
    fi
    sleep 10
done
grep -Eq '^[0-9]+$' "$prev/relay61/exit"
ready=$(( $(stat -c %Y "$prev/relay61/exit")+310 ))
echo "TP4 no earlier than $ready"
verify_sources
"${entry[@]}" plan "${args[@]}" | cmp - plan.json
while true;do
    [[ ! -e "$J/start" ]]
    ! compgen -G "$r/$tag.*" || exit 74
    now=$(date +%s)
    ((now+2620<until_utc)) || exit 75
    if ((now<ready));then sleep 1;continue;fi
    if [[ -e "$r/.main-state/tp4.json" ]];then sleep 10;continue;fi
    if ! info=$(timeout 20s npu-smi info) || [[ $(grep -Ec 'No running processes found in NPU [2345][[:space:]]' <<<"$info") != 4 ]];then
        sleep 6
        continue
    fi
    verify_main
    verify_sources
    date -u
    rc=0
    python3 -B "$ADMIT" --config "$r/YYP_LEASE_CONFIG.json" --wait-seconds 100 tp4 "$tag" -- \
        timeout -k 70s 2210s "${entry[@]}" run "${args[@]}" || rc=$?
    if ((rc==0));then break;fi
    if ((rc!=75)) || compgen -G "$r/$tag.*" >/dev/null;then exit "$rc";fi
    sleep 12
done
owners=("$r/$tag".*)
[[ ${#owners[@]} == 1 && -d "${owners[0]}" && ! -L "${owners[0]}" ]]
owner=${owners[0]}
grep -qx 0 "$owner/exit_code"
(cd "$owner";sha256sum --quiet -c SHA256SUMS;sha256sum SHA256SUMS)
rc=0
"${entry[@]}" audit "${args[@]}" "$owner" > audit.json || rc=$?
echo "$rc" > audit-exit
[[ "$rc" == 0 || "$rc" == 2 ]]
sha256sum audit.json start evidence
set +e
"${entry[@]}" audit "${args[@]}" "$owner" | cmp - audit.json
code=("${PIPESTATUS[@]}")
set -e
[[ "${code[*]}" == "$rc 0" ]] || exit 78
date -u
exit "$rc"
