#!/usr/bin/env bash
# bash relay105.sh tw105-TAG CARD ABS_OWNER STEP LAYER END_EPOCH LAUNCH_SHA META_SHA [DELAY]
# Set D, ADMIT and PY as for S104. Every trial belongs to a single MAIN owner.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
: "${D:?}" "${ADMIT:?require MAIN}" "${PY:?require image python}"
[[ $# == 8 || $# == 9 ]]
[[ $1 =~ ^tw105-[a-z0-9-]+$ && $2 =~ ^[2-5]$ && $4 =~ ^[1-9][0-9]*$ && $5 =~ ^(0|[1-9][0-9]?)$ ]]
[[ $6 =~ ^[1-9][0-9]{9}$ && $7 =~ ^[0-9a-f]{64}$ && $8 =~ ^[0-9a-f]{64}$ ]]
tag=$1
card=$2
previous=$3
step=$4
layer=$5
until_arg=$6
pin=$7
meta=$8
delay=${9:-0}
[[ $delay =~ ^(0|[1-9][0-9]{0,4})$ && -x "$PY" && -d "$previous" && -O "$previous" ]]
if ((card == 3 && delay < 310)); then delay=310; fi
r=$(dirname "$D")
[[ $(dirname "$PWD") == "$D" && $(realpath -e "$D") == "$D" ]]
[[ $(realpath -e "$previous") == "$previous" && $(dirname "$previous") == "$r" && $(basename "$previous") == tw102-*.* ]]
unset ASCEND_RT_VISIBLE_DEVICES
frame="$previous/Bobs/slots102-r$((card-2))/s$step-l$layer"
verify_sources() {
    echo "$pin  launch.sha256" | sha256sum --quiet -c -
    sha256sum --quiet -c launch.sha256
    for f in replay105.py replay105_owner.sh relay105.sh; do
        grep -Fqx "$(sha256sum "$f")" launch.sha256
    done
    echo "58d9b7e0f927a409ac5b12d5b5c6e233b68294adaa60cd0076bf963e8c2a1596  $ADMIT" | sha256sum --quiet -c -
    echo "$meta  $frame/meta.json" | sha256sum --quiet -c -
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
marker="$previous/SHA256SUMS"
[[ -s "$previous/owner.procstat" && -s "$previous/started_target_clock" ]]
while ! [[ -s "$marker" && -s "$previous/ended_target_clock" ]]; do budget; sleep 5; done
grep -qx '0' "$previous/exit_code"
sha256sum "$marker" "$previous/owner.procstat" "$previous/started_target_clock"
echo "frame=$frame meta=$meta physical=$card end=$until_utc delay=$delay"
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
        bash "$PWD/replay105_owner.sh" "$card" "$pin" "$PY" "$D" "$previous" "$step" "$layer" "$meta" || rc=$?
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
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
"$PY" -B replay105.py audit "$card" "$previous" "$step" "$layer" "$meta" \
    --report "$owner/replay105.json" > "$L/audit.json" || rc=$?
[[ $rc == 0 || $rc == 2 ]] || exit "$rc"
sha256sum "$owner/replay105.json" "$L/audit.json"
exit "$rc"
