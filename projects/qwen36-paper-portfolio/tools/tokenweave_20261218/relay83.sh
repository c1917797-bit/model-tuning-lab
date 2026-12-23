#!/usr/bin/env bash
# Independent diagnostic. Never reuse a previous reservation or rank output.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
r=$(dirname "${D:?}")
[[ $# == 4 && $1 =~ ^tw83-(crc|cal)[0-9]+$ && $2 =~ ^[a-f0-9]{64}$ && $3 =~ ^(crc|cal)$ && $4 =~ ^[2-5]$ ]]
tag=$1
pin=$2
action=$3
card=$4
[[ "$tag" == tw83-"$action"* ]]
echo "$pin  launch.sha256"|sha256sum --quiet -c -
: "${ADMIT:?require MAIN}" "${PY:?require image python}"
unset ASCEND_RT_VISIBLE_DEVICES
sha256sum --quiet -c launch.sha256
sha256sum --quiet -c external.sha256
if [[ $action == crc ]];then
    echo "${CRC83_PIN:?}  crc.sha256"|sha256sum --quiet -c -
    sha256sum --quiet -c crc.sha256
fi
L="relay-$action"
mkdir "$L"
printf '%s %s\n' "$$" "$(awk '{print $22}' "/proc/$$/stat")" > "$L/identity"
exec >"$L/log" 2>&1
trap 'rc=$?;date -u;echo "$rc" > "$L/exit"' EXIT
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
print(int(min(time.time()+1800,datetime.fromisoformat(x["utc_stop"]).timestamp()-180,
              time.time()+x["boottime_stop_seconds"]-time.clock_gettime(time.CLOCK_BOOTTIME)-180)))
PY
)


date -u
test -x "$PY"
duration=240
if [[ "$action" == crc ]];then duration=1150;fi
prev="$r/tw81-p1.35lReqli"
echo "3da708c64d4cff5e25b8b1dd66ec47e8bdb485ed72c33a8579370106f33a67d9  $prev/SHA256SUMS"|sha256sum --quiet -c -
ready=$(( $(stat -c %Y "$prev/SHA256SUMS")+310 ))
while true;do
    ! compgen -G "$r/$tag.*" || exit 74
    now=$(date +%s)
    ((now+duration+140<until_utc)) || exit 75
    if ((now<ready)) || [[ -e "$r/.main-state/tp4.json" ]];then sleep 7;continue;fi
    if ! info=$(timeout 20s npu-smi info) || ! grep -Eq "No running processes found in NPU $card[[:space:]]" <<<"$info";then
        sleep 8
        continue
    fi
    verify_main
    date -u
    rc=0
    python3 -B "$ADMIT" --config "$r/YYP_LEASE_CONFIG.json" single "$tag" "$card" "$duration" -- \
        bash "$PWD/worker83.sh" "$action" "$card" "$pin" || rc=$?
    if ((rc!=75)) || compgen -G "$r/$tag.*" >/dev/null;then break;fi
    sleep 12
done
owners=("$r/$tag.physical-$card."*)
[[ ${#owners[@]} == 1 && -d "${owners[0]}" && ! -L "${owners[0]}" ]]
owner=${owners[0]}
grep -qx "$rc" "$owner/exit_code"
(cd "$owner";sha256sum --quiet -c SHA256SUMS;sha256sum SHA256SUMS)
if [[ "$action" == cal && "$rc" == 0 ]];then
    sha256sum "$owner/campaign.json"
elif [[ "$action" == crc && -s crc83/xy-summary.json ]];then
    sha256sum crc83/xy-summary.json crc83/optimization-result.json
fi
date -u
exit "$rc"
