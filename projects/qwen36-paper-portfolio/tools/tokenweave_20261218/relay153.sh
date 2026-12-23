#!/usr/bin/env bash
# S153. Q64 S53 native order check, no timing credit. Enforce release time before TP4.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
Y=$PWD
D=$(realpath "${D:?}")
r=$(dirname "$D")
[[ $(dirname "$Y") == "$D" && "$#" == 2 && "$1" =~ ^tw153-q64$ ]]
tag=$1
: "${ADMIT:?require MAIN}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
echo "$2  launch.sha256"|sha256sum --quiet -c -
sha256sum --quiet -c launch.sha256
mkdir relay153
ticks=$(awk '{print $22}' "/proc/$$/stat")
[[ $ticks =~ ^[0-9]+$ ]]
printf '%s %s\n' "$$" "$ticks" > relay153/identity
exec >relay153/log 2>&1
trap 'rc=$?;date -u;echo "$rc" > "$Y/relay153/exit"' EXIT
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
print(int(min(time.time()+19200,datetime.fromisoformat(x["utc_stop"]).timestamp()-180,
              time.time()+x["boottime_stop_seconds"]-time.clock_gettime(time.CLOCK_BOOTTIME)-180)))
PY
)


Q="$D/tw142-queue.utN3uESI"
W="$D/tw151-q32.5V4GBBzv"
echo "6d0f15b785a5ad8f209ae2ede0b087a5593ec4f3ca7d195583a138c3cc50b1a1  $Q/launch.sha256"|sha256sum --quiet -c -
echo "e9257e668e707d2adb096bb4669372d0c06c8d8587e93dc52a19b3a60c6bc16d  $W/launch.sha256"|sha256sum --quiet -c -
(cd "$Q";sha256sum --quiet -c launch.sha256)
(cd "$W";sha256sum --quiet -c launch.sha256)
# Use an actual wait transition with a finished Q64 pair, allow single-card handoff.
ready_at() {
    python3 -B - "$Q" "$W" <<'PY'
import json,sys,time
from pathlib import Path
q,w=map(Path,sys.argv[1:])
def latest(d,pid,ticks):
    arr=Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()
    if arr[0] in ("X","Z") or int(arr[19])!=ticks or (d/"failure.json").exists():
        raise ValueError("peer stopped")
    events=[json.loads(line) for line in (d/"queue.log").read_text().splitlines()
            if line.startswith('{"') and line.endswith("}")]
    return events[-1]
a=latest(q,2414990,707452573)
b=latest(w,2451432,709500496)
if a["event"]!="waiting" or b["event"]!="waiting" or not all(p.is_file() for p in (q/"part-007/results.sha256",w/"part-000/results.sha256")):
    print(0)
else:
    for p in (q/"part-007/compare.json",w/"part-000/compare.json"):
        if not json.loads(p.read_bytes())["non_regression"]:
            raise ValueError("prior regression")
    left=a["earliest"]-time.time()
    if 0<left<=5:
        time.sleep(left)
    print(int(a["earliest"])+1 if left>5 else int(a["earliest"]))
PY
}
H="$D/tw41-cache.7FXX4Eoi"
W38="$D/tw38-oracle.PYEzbwtI"
echo "c370ffe18bf5f50ac16aa54666c793ef72caec4b54982676fbcb42b82dbb25eb  $H/launch.sha256" |sha256sum --quiet -c -
(cd "$H";sha256sum --quiet -c launch.sha256)
entry=(env PYTHONPATH="$H:$W38:$D/tw19wd:$D/tw22paper" python3 -B "$Y/native153.py")
check_site() {
    verify_main
    sha256sum --quiet -c launch.sha256
    "${entry[@]}" plan | cmp - plan.json
}
check_site
date -u
echo "one Q64 order check after both quality pairs"
while true; do
    ! compgen -G "$r/$tag.*" || exit 74
    now=$(date +%s)
    ((now+2820<until_utc)) || exit 75
    ready=$(ready_at)
    now=$(date +%s)
    if ((ready==0 || now<ready)) || [[ -e "$r/.main-state/tp4.json" ]];then sleep 3;continue;fi
    if ! info=$(timeout 20s npu-smi info) || [[ $(grep -Ec 'No running processes found in NPU [2345][[:space:]]' <<<"$info") != 4 ]];then
        sleep 6
        continue
    fi
    [[ $(ready_at) == "$ready" ]] || continue
    verify_main
    sha256sum --quiet -c launch.sha256
    date -u
    rc=0
    python3 -B "$ADMIT" --config "$r/YYP_LEASE_CONFIG.json" --wait-seconds 120 tp4 "$tag" -- \
        timeout -k 95s 2310s "${entry[@]}" run || rc=$?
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
"${entry[@]}" audit "$owner" > audit.json || rc=$?
echo "$rc" > audit-exit
((rc==0 || rc==2)) || exit "$rc"
sha256sum audit.json
exit "$rc"
