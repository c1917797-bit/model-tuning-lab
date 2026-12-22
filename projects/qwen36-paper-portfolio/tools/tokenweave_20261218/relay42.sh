#!/usr/bin/env bash
# One independent Q32 admission experiment. No persistent lock or busy device.
set -eCuo pipefail
umask 077
D=$(realpath "${D:?}")
H=$(cd "$(dirname "$0")" && pwd -P)
r=$(dirname "$D")
cd "$H"
[[ $(dirname "$H") == "$D" && "$#" == 2 && "$1" =~ ^tw42-f[0-9]+$ ]]
: "${ADMIT:?require MAIN}"
prefix=$1
prior=$(realpath "$2")
[[ $(dirname "$prior") == "$D" && $prior != "$H" ]]
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
sha256sum --quiet -c launch.sha256
mkdir relay42
printf '%s %s\n' "$$" "$(awk '{print $22}' "/proc/$$/stat")" > relay42/identity
exec >relay42/log 2>&1
trap 'rc=$?;date -u;echo "$rc" > relay42/exit' EXIT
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
print(int(min(time.time()+15500,datetime.fromisoformat(x["utc_stop"]).timestamp()-180,
              time.time()+x["boottime_stop_seconds"]-time.clock_gettime(time.CLOCK_BOOTTIME)-180)))
PY
)


entry=(env PYTHONPATH="$D/tw19wd:$D/tw22paper" python3 -B "$H/free42.py")
date -u
echo "waiting for ${prior##*/}"
# The two research questions are independent. Require the previous pair to
# finish and release MAIN, irrespective of its scientific result.
while [[ ! -s "$prior/relay41/exit" ]];do
    (( $(date +%s)+5600 < until_utc )) || exit 75
    sleep 12
done
grep -Eq '^[0-9]+$' "$prior/relay41/exit"
ready=$(( $(stat -c %Y "$prior/relay41/exit") + 310 ))
for role in Aobs Bobs;do
    letter=${role:0:1}
    tag="$prefix${letter,,}"
    args=("$role" --helpers "$D/pressure02")
    verify_main
    sha256sum --quiet -c launch.sha256
    "${entry[@]}" plan "${args[@]}" | cmp - "$role-plan.json"
    [[ ! -e "free42-$role.start" ]]
    echo "waiting $tag"
    while true;do
        ! compgen -G "$r/$tag.*" || exit 74
        now=$(date +%s)
        reserve=2550
        if [[ "$role" == Aobs ]];then reserve=5550;fi
        ((now+reserve<until_utc)) || exit 75
        if ((now<ready)) || [[ -e "$r/.main-state/tp4.json" ]];then sleep 6;continue;fi
        if ! info=$(timeout 20s npu-smi info) || [[ $(grep -Ec 'No running processes found in NPU [2345][[:space:]]' <<<"$info") != 4 ]];then
            sleep 7
            continue
        fi
        verify_main
        sha256sum --quiet -c launch.sha256
        date -u
        rc=0
        python3 -B "$ADMIT" --config "$r/YYP_LEASE_CONFIG.json" --wait-seconds 120 tp4 "$tag" -- \
            timeout -k 70s 2210s "${entry[@]}" run "${args[@]}" || rc=$?
        if ((rc==0));then break;fi
        if ((rc!=75)) || compgen -G "$r/$tag.*" >/dev/null || [[ -e "free42-$role.start" ]];then exit "$rc";fi
        sleep 12
    done
    owners=("$r/$tag".*)
    [[ ${#owners[@]} == 1 && -d "${owners[0]}" && ! -L "${owners[0]}" ]]
    owner=${owners[0]}
    grep -qx 0 "$owner/exit_code"
    (cd "$owner";sha256sum --quiet -c SHA256SUMS;sha256sum SHA256SUMS)
    ready=$(( $(stat -c %Y "$owner/exit_code") + 310 ))
    rc=0
    "${entry[@]}" audit "${args[@]}" --owner "$owner" > "$tag-audit.json" || rc=$?
    echo "$rc" > "$tag-exit"
    if ((rc!=0 && rc!=2));then exit "$rc";fi
    "${entry[@]}" recheck "${args[@]}" | cmp - "$tag-audit.json"
    sha256sum "$tag-audit.json" "free42-$role.seal"
    date -u
    if ((rc));then exit "$rc";fi
done
