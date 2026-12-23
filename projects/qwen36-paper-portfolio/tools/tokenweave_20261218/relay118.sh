#!/usr/bin/env bash
# bash relay118.sh tw118-f1 PREVIOUS_TP4_OWNER_ABS END_EPOCH LAUNCH_SHA
# Independent MAIN single-card phases. A nonzero phase retains its evidence.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
: "${D:?}" "${ADMIT:?require MAIN}" "${PY:?require image python}"
[[ $# == 4 && $1 =~ ^tw118-[a-z0-9-]+$ && $3 =~ ^[1-9][0-9]{9}$ && $4 =~ ^[0-9a-f]{64}$ ]]
tag=$1
previous=$2
until_arg=$3
# Override RANKS with a space-separated subset when coordinating handoffs.
pin=$4
[[ ${RANKS:-"2 0 3 1"} =~ ^[0-3]([[:blank:]][0-3]){0,3}$ ]]
read -r -a ranks <<< "${RANKS:-2 0 3 1}"
declare -A used=()
for rank in "${ranks[@]}"; do
    [[ -z ${used[$rank]:-} ]]
    used[$rank]=1
done
r=$(dirname "$D")
[[ $(dirname "$PWD") == "$D" && $(realpath -e "$D") == "$D" && -x "$PY" ]]
[[ $(realpath -e "$previous") == "$previous" && -O "$previous" && -d "$previous" ]]
[[ $(dirname "$previous") == "$r" && $(basename "$previous") == tw*.* ]]
unset ASCEND_RT_VISIBLE_DEVICES
reader="$D/tw75-fia.lKVb3pqE"
verify_sources() {
    echo "$pin  launch.sha256" | sha256sum --quiet -c -
    sha256sum --quiet -c launch.sha256
    for f in fia112.py fia118.py relay118.sh fia118_owner.sh; do
        grep -Fqx "$(sha256sum "$f")" launch.sha256
    done
    echo "58d9b7e0f927a409ac5b12d5b5c6e233b68294adaa60cd0076bf963e8c2a1596  $ADMIT" | sha256sum --quiet -c -
    (cd "$reader"
     echo "213d4224298293c7d327ff3fc8982acd15e9c05e03a741767dcfd84188de608c  launch.sha256" | sha256sum --quiet -c -
     sha256sum --quiet -c launch.sha256)
}
verify_sources
L=relay118
mkdir "$L"
printf '%s %s\n' "$$" "$(awk '{print $22}' "/proc/$$/stat")" > "$L/identity"
exec >"$L/log" 2>&1
trap 'rc=$?;date -u;echo "$rc" > "$L/exit"' EXIT
date -u
until_utc=$(python3 -B - "$r" "$until_arg" <<'PY'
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
print(int(min(int(sys.argv[2]),datetime.fromisoformat(x["utc_stop"]).timestamp()-180,
              time.time()+x["boottime_stop_seconds"]-time.clock_gettime(time.CLOCK_BOOTTIME)-180)))
PY
)
duration=150
budget() { (( $(date +%s)+duration+140 < until_utc )) || exit 75; }
marker="$previous/SHA256SUMS"
[[ -s "$previous/owner.procstat" && -s "$previous/started_target_clock" ]]
while ! [[ -s "$marker" && -s "$previous/ended_target_clock" ]]; do budget; sleep 5; done
grep -Eq '^[0-9]+$' "$previous/exit_code"
sha256sum "$marker" "$previous/owner.procstat" "$previous/started_target_clock"
finish=$(stat -c %Y "$marker")
echo "handoff=$finish end=$until_utc"
one() {
    local rank=$1 card=$((2+$1)) rc=0 ready=$finish
    local id="$tag-r$rank" manifest source owner
    if (( card == 3 )); then ready=$((finish+310)); fi
    source="$r/tw29-capturea31.v30Wh9aW/Aobs/private31-r$rank"
    manifest=$(PYTHONPATH="$reader" python3 -B fia118.py pin "$rank")
    echo "$manifest  $source/manifest.json" | sha256sum --quiet -c -
    while true; do
        budget
        ! compgen -G "$r/$id.*" || exit 74
        if (( $(date +%s)<ready )) || [[ -e "$r/.main-state/tp4.json" ]]; then sleep 5; continue; fi
        if ! info=$(timeout 20s npu-smi info) || ! grep -Eq "No running processes found in NPU $card[[:space:]]" <<<"$info"; then
            sleep 7
            continue
        fi
        verify_sources
        budget
        date -u
        rc=0
        python3 -B "$ADMIT" --config "$r/YYP_LEASE_CONFIG.json" single "$id" "$card" "$duration" -- \
            bash "$PWD/fia118_owner.sh" "$PY" "$source" "$rank" "$D" "$pin" || rc=$?
        if ((rc!=75)) || compgen -G "$r/$id.*" >/dev/null; then break; fi
        sleep 7
    done
    owners=("$r/$id.physical-$card."*)
    [[ ${#owners[@]} == 1 && -d "${owners[0]}" && ! -L "${owners[0]}" ]] || exit 76
    owner=${owners[0]}
    grep -qx "$rc" "$owner/exit_code"
    (cd "$owner"; sha256sum --quiet -c SHA256SUMS; sha256sum SHA256SUMS)
    [[ $rc == 0 || $rc == 2 ]] || exit "$rc"
    verify_sources
    PYTHONPATH="$reader" python3 -B fia118.py audit "$rank" "$owner/fia118.json" > "$L/audit-$rank.json"
    python3 -B - "$L/audit-$rank.json" "$rc" <<'PY'
import json,sys
if int(sys.argv[2]) != (0 if json.load(open(sys.argv[1]))["exact"] else 2):
    raise SystemExit("unexpected verdict")
PY
    sha256sum "$owner/fia118.json" "$L/audit-$rank.json"
    date -u
    exit "$rc"
}
pids=()
for rank in "${ranks[@]}"; do
    (one "$rank") > "$L/log-$rank" 2>&1 &
    pids+=("$!")
done
overall=0
for pid in "${pids[@]}"; do
    rc=0
    wait "$pid" || rc=$?
    echo "$pid finished $rc"
    if ((rc==2 && overall==0)); then overall=2; elif ((rc!=2 && rc!=0)); then overall=1; fi
done
exit "$overall"
