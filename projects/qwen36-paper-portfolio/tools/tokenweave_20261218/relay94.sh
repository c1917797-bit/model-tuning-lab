#!/usr/bin/env bash
# Independent diagnostic. Never reuse a previous reservation or rank output.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
r=$(dirname "${D:?}")
[[ "$#" == 3 && $1 =~ ^tw94-f[0-9]+$ && $2 =~ ^[a-f0-9]{64}$ ]]
tag=$1
pin=$2
echo "$pin  launch.sha256"|sha256sum --quiet -c -
previous=$(realpath -e "$3")
[[ $(dirname "$previous") == "$r" && $(basename "$previous") == tw93-p1.a6RXovWQ ]]
: "${ADMIT:?require MAIN}" "${PY:?require image python}"
unset ASCEND_RT_VISIBLE_DEVICES
sha256sum --quiet -c launch.sha256
mkdir relay94
printf '%s %s\n' "$$" "$(awk '{print $22}' "/proc/$$/stat")" > relay94/identity
exec >relay94/log 2>&1
trap 'rc=$?;date -u;echo "$rc" > relay94/exit' EXIT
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
print(int(min(time.time()+1430,datetime.fromisoformat(x["utc_stop"]).timestamp()-180,
              time.time()+x["boottime_stop_seconds"]-time.clock_gettime(time.CLOCK_BOOTTIME)-180)))
PY
)


date -u
test -x "$PY"
grep -qx '2026-12-23T01:51:29Z' "$previous/started_target_clock"
awk '$1==2344474 && $22==704807098 {ok=1} END{exit !ok}' "$previous/owner.procstat"
while ! [[ -s "$previous/ended_target_clock" && -s "$previous/SHA256SUMS" ]];do
    (( $(date +%s)+825<until_utc )) || exit 75
    sleep 5
done
echo "bae516c66f8882251452a14780718742aa25566f93ec4f7e1e163d762b24ca82  $previous/SHA256SUMS"|sha256sum --quiet -c -
grep -qx '0' "$previous/exit_code"
grep -qx '2' "$D/tw93-ai_cpu.q58X9UDM/relay93/exit"
echo "3c892c63ec3dedade49e88360eff0ef90aa91f4a268091996df9c2b33f734b62  parent.json"|sha256sum --quiet -c -
finish=$(stat -c %Y "$previous/SHA256SUMS")
echo "S93 closed $finish"
one(){
    local rank=$1 card=$((2+$1)) rc=0 ready=$((finish+12))
    local id="$tag-r$rank"
    # Preserve the five-minute handoff on card 3. Other cards use MAIN independently.
    if [[ $card == 3 ]];then ready=$((finish+305));fi
    local source="$r/tw79-fla.fXEk5QGu/Bobs/private79-r$rank"
    local manifest
    manifest=$(python3 -B -c "import json;print(json.load(open('parent.json'))['timing79'][$rank]['event_sha256'])")
    echo "$manifest  $source/events.jsonl" | sha256sum --quiet -c -
    python3 -B fla94.py "$source" "$rank" "$manifest" --inspect
    while true;do
        ! compgen -G "$r/$id.*" || exit 74
        now=$(date +%s)
        ((now+470<until_utc)) || exit 75
        if ((now<ready));then sleep 3;continue;fi
        if [[ -e "$r/.main-state/tp4.json" ]];then sleep 10;continue;fi
        if ! info=$(timeout 20s npu-smi info) || ! grep -Eq "No running processes found in NPU $card[[:space:]]" <<<"$info";then
            sleep 7
            continue
        fi
        verify_main
        echo "$pin  launch.sha256" |sha256sum --quiet -c -
        sha256sum --quiet -c launch.sha256
        date -u
        rc=0
        python3 -B "$ADMIT" --config "$r/YYP_LEASE_CONFIG.json" single "$id" "$card" 300 -- \
            bash "$PWD/worker94.sh" "$PY" "$source" "$rank" "$manifest" "$D" || rc=$?
        if ((rc!=75)) || compgen -G "$r/$id.*" >/dev/null;then break;fi
        sleep 14
    done
    owners=("$r/$id.physical-$card."*)
    [[ ${#owners[@]} == 1 && -d "${owners[0]}" && ! -L "${owners[0]}" ]]
    owner=${owners[0]}
    grep -qx "$rc" "$owner/exit_code"
    (cd "$owner";sha256sum --quiet -c SHA256SUMS;sha256sum SHA256SUMS)
    if [[ "$rc" != 0 && "$rc" != 2 ]]; then exit "$rc";fi
    python3 -B fla94.py "$source" "$rank" "$manifest" --audit "$owner/fla94.json" > "relay94/audit-$rank.json"
    python3 -B - "$owner/fla94.json" "$rank" "$rc" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))
if x["rank"]!=int(sys.argv[2]) or int(sys.argv[3])!=(0 if x["exact"] else 2):
    raise ValueError("exit or rank mismatch")
PY
    sha256sum "relay94/audit-$rank.json" "$owner/fla94.json"
    date -u
    exit "$rc"
}
pids=()
for rank in 0 2 3 1;do
    (one "$rank") > "relay94/log-$rank" 2>&1 &
    pids+=("$!")
done
overall=0
for pid in "${pids[@]}";do
    rc=0
    wait "$pid" || rc=$?
    echo "$pid finished $rc"
    if ((rc==2 && overall==0));then overall=2;elif ((rc!=2 && rc!=0));then overall=1;fi
done
exit "$overall"
