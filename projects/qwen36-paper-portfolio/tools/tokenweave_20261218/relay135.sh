#!/usr/bin/env bash
# S135. Controlled native reconstruction, no timing credit. Enforce release time before TP4.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
Y=$PWD
D=$(realpath "${D:?}")
r=$(dirname "$D")
[[ $(dirname "$Y") == "$D" && "$#" == 2 && "$1" =~ ^tw135-r2$ ]]
tag=$1
: "${ADMIT:?require MAIN}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
echo "$2  launch.sha256"|sha256sum --quiet -c -
sha256sum --quiet -c launch.sha256
mkdir relay135
ticks=$(awk '{print $22}' "/proc/$$/stat")
[[ $ticks =~ ^[0-9]+$ ]]
printf '%s %s\n' "$$" "$ticks" > relay135/identity
exec >relay135/log 2>&1
trap 'rc=$?;date -u;echo "$rc" > "$Y/relay135/exit"' EXIT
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
print(int(min(time.time()+5000,datetime.fromisoformat(x["utc_stop"]).timestamp()-180,
              time.time()+x["boottime_stop_seconds"]-time.clock_gettime(time.CLOCK_BOOTTIME)-180)))
PY
)


prev="$D/tw135-replay.QgI0Zqu4/relay135"
echo "7a8951d13f2ed60ffe724cd39f8db9f4a8a341541dec33dcc401392b181b2802  $r/tw135-r1.IZmnTEji/SHA256SUMS"|sha256sum --quiet -c -
grep -qx 1 "$r/tw135-r1.IZmnTEji/exit_code"
grep -qx '2393475 706791729' "$prev/identity"
grep -qx 1 "$prev/exit"
[[ ! -e "$r/tw135-r1.IZmnTEji/Aobs" ]]
read -r pid ticks <"$prev/identity"
[[ ! -e "/proc/$pid/stat" || $(awk '{print $22}' "/proc/$pid/stat") != "$ticks" ]]
ready=$(( $(stat -c %Y "$prev/exit")+310 ))
entry=(env PYTHONPATH="$D/tw19wd:$D/tw22paper" python3 -B "$Y/native135.py")
check_site() {
    verify_main
    sha256sum --quiet -c launch.sha256
    "${entry[@]}" plan "$D" | cmp - plan.json
}
check_site
date -u
echo "not before $ready"
while true; do
    ! compgen -G "$r/$tag.*" || exit 74
    now=$(date +%s)
    ((now+2350<until_utc)) || exit 75
    if ((now<ready)) || [[ -e "$r/.main-state/tp4.json" ]];then sleep 6;continue;fi
    if ! info=$(timeout 20s npu-smi info) || [[ $(grep -Ec 'No running processes found in NPU [2345][[:space:]]' <<<"$info") != 4 ]];then
        sleep 6
        continue
    fi
    check_site
    date -u
    rc=0
    python3 -B "$ADMIT" --config "$r/YYP_LEASE_CONFIG.json" --wait-seconds 120 tp4 "$tag" -- \
        timeout -k 95s 2080s "${entry[@]}" run "$D" || rc=$?
    if ((rc==0));then break;fi
    if ((rc!=75)) || compgen -G "$r/$tag.*" >/dev/null;then exit "$rc";fi
    sleep 12
done
owners=("$r/$tag".*)
[[ ${#owners[@]} == 1 && -d "${owners[0]}" && ! -L "${owners[0]}" ]]
owner=${owners[0]}
grep -qx 0 "$owner/exit_code"
list="$Y/owner.evidence"
(cd "$owner";sha256sum --quiet -c SHA256SUMS
 find . -type f -print0 |LC_ALL=C sort -z|xargs -0 sha256sum > "$list"
 sha256sum --quiet -c "$list";sha256sum SHA256SUMS)
sha256sum "$list";date -u
check_site
rc=0
"${entry[@]}" audit "$D" "$owner" > audit.json || rc=$?
echo "$rc" > audit-exit
((rc==0 || rc==2)) || exit "$rc"
sha256sum audit.json
exit "$rc"
