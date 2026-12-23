#!/usr/bin/env bash
# One launcher per card, with distinct tags. Example:
# bash relay104.sh tw104-s1r0 2 PREVIOUS_TP4_OWNER_OR_RELAY END_EPOCH LAUNCH_SHA [HANDOFF_SECONDS]
# D, ADMIT and PY must refer to the current authorized deployment.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
: "${D:?}" "${ADMIT:?require MAIN}" "${PY:?require image python}"
[[ $# == 5 || $# == 6 ]]
[[ $1 =~ ^tw104-[a-z0-9-]+$ && $2 =~ ^[2-5]$ && $4 =~ ^[1-9][0-9]{9}$ && $5 =~ ^[0-9a-f]{64}$ ]]
tag=$1
card=$2
previous=$(realpath -e "$3")
until_arg=$4
pin=$5
delay=${6:-310}
[[ $delay =~ ^(0|[1-9][0-9]{0,4})$ && -x "$PY" && -d "$previous" && -O "$previous" ]]
r=$(dirname "$D")
[[ $(dirname "$PWD") == "$D" && $(realpath -e "$D") == "$D" ]]
unset ASCEND_RT_VISIBLE_DEVICES
verify_sources() {
    echo "$pin  launch.sha256" | sha256sum --quiet -c -
    sha256sum --quiet -c launch.sha256
    for f in stripe104.py stripe104_owner.sh relay104.sh; do
        grep -Fqx "$(sha256sum "$f")" launch.sha256
    done
    echo "58d9b7e0f927a409ac5b12d5b5c6e233b68294adaa60cd0076bf963e8c2a1596  $ADMIT" | sha256sum --quiet -c -
}
verify_sources
L="relay-$tag"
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
duration=300
budget() { (( $(date +%s)+duration+140 < until_utc )) || exit 75; }
# The predecessor is a handoff constraint only. S104 consumes no TP4 outputs.
echo "previous=$previous end=$until_utc delay=$delay physical=$card"
if [[ $(dirname "$previous") == "$r" && $(basename "$previous") == tw*.* ]]; then
    [[ -s "$previous/owner.procstat" && -s "$previous/started_target_clock" ]]
    marker="$previous/SHA256SUMS"
    while ! [[ -s "$marker" && -s "$previous/ended_target_clock" ]]; do budget; sleep 5; done
    grep -Eq '^[0-9]+$' "$previous/exit_code"
    sha256sum "$marker" "$previous/owner.procstat" "$previous/started_target_clock"
elif [[ $(dirname "$(dirname "$previous")") == "$D" && $(basename "$previous") == relay* ]]; then
    marker="$previous/exit"
    read -r pid ticks <"$previous/identity"
    [[ $pid =~ ^[1-9][0-9]*$ && $ticks =~ ^[0-9]+$ ]]
    while ! [[ -s "$marker" ]]; do
        budget
        if ! [[ -O /proc/$pid/stat && $(awk '{print $22}' "/proc/$pid/stat") == "$ticks" ]]; then
            sleep 3
            [[ -s "$marker" ]] || exit 76
            break
        fi
        sleep 5
    done
    grep -Eq '^[0-9]+$' "$marker"
    sha256sum "$previous/identity" "$marker"
else
    exit 64
fi
ready=$(( $(stat -c %Y "$marker")+delay ))
while true; do
    budget
    ! compgen -G "$r/$tag.*" || exit 74
    if (( $(date +%s)<ready )) || [[ -e "$r/.main-state/tp4.json" ]]; then sleep 5; continue; fi
    if ! info=$(timeout 20s npu-smi info) || ! grep -Eq "No running processes found in NPU $card[[:space:]]" <<<"$info"; then
        sleep 7
        continue
    fi
    verify_sources
    budget
    date -u
    rc=0
    python3 -B "$ADMIT" --config "$r/YYP_LEASE_CONFIG.json" single "$tag" "$card" "$duration" -- \
        bash "$PWD/stripe104_owner.sh" "$card" "$pin" "$PY" "$D" || rc=$?
    if ((rc!=75)) || compgen -G "$r/$tag.*" >/dev/null; then break; fi
    sleep 7
done
owners=("$r/$tag.physical-$card."*)
[[ ${#owners[@]} == 1 && -d "${owners[0]}" && ! -L "${owners[0]}" ]] || exit 76
owner=${owners[0]}
grep -qx "$rc" "$owner/exit_code"
(cd "$owner"; sha256sum --quiet -c SHA256SUMS; sha256sum SHA256SUMS)
((rc==0)) || exit "$rc"
verify_sources
python3 -B stripe104.py audit "$owner/stripe104.json" > "$L/audit.json" || rc=$?
[[ $rc == 0 || $rc == 2 ]] || exit "$rc"
sha256sum "$owner/stripe104.json" "$L/audit.json"
exit "$rc"
