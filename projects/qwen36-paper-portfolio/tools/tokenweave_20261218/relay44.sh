#!/usr/bin/env bash
# Independent diagnostic. Never reuse a previous reservation or rank output.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
r=$(dirname "${D:?}")
[[ "$#" == 3 && $1 =~ ^tw44-f[0-9]+$ && $2 =~ ^[a-f0-9]{64}$ ]]
tag=$1
pin=$2
previous=$(realpath -e "$3")
[[ $(dirname "$previous") == "$r" && $(basename "$previous") == tw41-c3r.Td8TZNNa ]]
: "${ADMIT:?require MAIN}" "${PY:?require image python}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
sha256sum --quiet -c launch.sha256
mkdir relay44
printf '%s %s\n' "$$" "$(awk '{print $22}' "/proc/$$/stat")" > relay44/identity
exec >relay44/log 2>&1
trap 'rc=$?;date -u;echo "$rc" > relay44/exit' EXIT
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
print(int(min(time.time()+3700,datetime.fromisoformat(x["utc_stop"]).timestamp()-180,
              time.time()+x["boottime_stop_seconds"]-time.clock_gettime(time.CLOCK_BOOTTIME)-180)))
PY
)


date -u
test -x "$PY"
grep -qx '2026-12-22T17:55:03Z' "$previous/started_target_clock"
while ! [[ -s "$previous/exit_code" ]];do
    (( $(date +%s)+820<until_utc )) || exit 75
    sleep 4
done
ready=$(( $(stat -c %Y "$previous/exit_code") + 302 ))
echo "TP4 no earlier than $ready"
while true;do
    ! compgen -G "$r/$tag.*" || exit 74
    now=$(date +%s)
    ((now+810<until_utc)) || exit 75
    if ((now<ready));then sleep 1;continue;fi
    if [[ -e "$r/.main-state/tp4.json" ]];then sleep 10;continue;fi
    if ! info=$(timeout 20s npu-smi info) || [[ $(grep -Ec 'No running processes found in NPU [2345][[:space:]]' <<<"$info") != 4 ]];then
        sleep 6
        continue
    fi
    verify_main
    sha256sum --quiet -c launch.sha256
    date -u
    rc=0
    python3 -B "$ADMIT" --config "$r/YYP_LEASE_CONFIG.json" --wait-seconds 100 tp4 "$tag" -- \
        timeout -k 40s 510s bash "$PWD/prefetch44_owner.sh" run "$D" "$pin" "$PY" || rc=$?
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
bash prefetch44_owner.sh audit "$D" "$pin" "$owner/results" > audit.json || rc=$?
echo "$rc" > audit-exit
[[ "$rc" == 0 || "$rc" == 2 ]]
sha256sum audit.json
set +e
bash prefetch44_owner.sh audit "$D" "$pin" "$owner/results" | cmp - audit.json
code=("${PIPESTATUS[@]}")
set -e
[[ "${code[*]}" == "$rc 0" ]] || exit 78
date -u
exit "$rc"
