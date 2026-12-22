#!/usr/bin/env bash
# S61 TP4 issue order screen and conditional independent holdout. Only MAIN obtains a device lease.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
r=$(dirname "${D:?}")
[[ "$#" == 0 ]]
J="$PWD"
[[ $(dirname "$J") == "$D" ]]
: "${ADMIT:?require MAIN}" "${PY:?require image python}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
sha256sum --quiet -c launch.sha256
mkdir relay61
printf '%s %s\n' "$$" "$(awk '{print $22}' "/proc/$$/stat")" > relay61/identity
exec >relay61/log 2>&1
trap 'rc=$?;date -u;echo "$rc" > "$J/relay61/exit"' EXIT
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
print(int(min(time.time()+11700,datetime.fromisoformat(x["utc_stop"]).timestamp()-180,
              time.time()+x["boottime_stop_seconds"]-time.clock_gettime(time.CLOCK_BOOTTIME)-180)))
PY
)


date -u
test -x "$PY"
prev="$D/tw60-state.9idZHFgG"
echo "2d9d5d05f67e8e38e35cfae3879f61030de244ee346e4d52365ed0b93e26a425  $prev/launch.sha256" |sha256sum --quiet -c -
read -r pid ticks <"$prev/relay60/identity"
[[ "$pid $ticks" == "2148368 702986537" ]]
while [[ ! -s "$prev/relay60/exit" ]];do
    (( $(date +%s)+1150<until_utc )) || exit 75
    if ! [[ -O /proc/$pid/stat && $(awk '{print $22}' "/proc/$pid/stat") == "$ticks" ]];then
        sleep 3
        test -s "$prev/relay60/exit" || exit 76
        break
    fi
    sleep 10
done
# No inference / numerical dependencies between these two experiments.
# Wait through all of S60 and leave a full single-card interval after it.
grep -Eq '^[0-9]+$' "$prev/relay60/exit"
phase() {
    local tag=$1 ready=$2 pin owner info now rc
    local -a owners code
    shift 2
    date -u
    sha256sum --quiet -c launch.sha256
    bash "$J/issue61_owner.sh" plan "$D" "$@" > "$tag-plan.json"
    if (( $# == 0 ));then cmp "$tag-plan.json" plan.json;fi
    pin=$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["pin"])' "$tag-plan.json")
    [[ "$pin" =~ ^[0-9a-f]{64}$ ]]
    echo "$tag $pin not before $ready"
    while true;do
        ! compgen -G "$r/$tag.*" || exit 74
        now=$(date +%s)
        ((now+1150<until_utc)) || exit 75
        if ((now<ready)) || [[ -e "$r/.main-state/tp4.json" ]];then sleep 6;continue;fi
        if ! info=$(timeout 20s npu-smi info) || [[ $(grep -Ec 'No running processes found in NPU [2345][[:space:]]' <<<"$info") != 4 ]];then
            sleep 7
            continue
        fi
        verify_main
        sha256sum --quiet -c launch.sha256
        rc=0
        date -u
        python3 -B "$ADMIT" --config "$r/YYP_LEASE_CONFIG.json" --wait-seconds 105 tp4 "$tag" -- \
            timeout -k 80s 800s bash "$J/issue61_owner.sh" run "$D" "$pin" "$PY" "$@" || rc=$?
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
    bash "$J/issue61_owner.sh" audit "$D" "$pin" "$owner/results" "$@" > "$tag-audit.json" || rc=$?
    echo "$rc" > "$tag-exit"
    [[ "$rc" == 0 || "$rc" == 2 ]] || exit "$rc"
    sha256sum "$tag-plan.json" "$tag-audit.json"
    set +e
    bash "$J/issue61_owner.sh" audit "$D" "$pin" "$owner/results" "$@" | cmp - "$tag-audit.json"
    code=("${PIPESTATUS[@]}")
    set -e
    [[ "${code[*]}" == "$rc 0" ]] || exit 78
    date -u
    if ((rc!=0));then exit "$rc";fi
}
phase tw61-s1 "$(( $(stat -c %Y "$prev/relay60/exit")+310 ))"
first=("$r/tw61-s1".*)
[[ ${#first[@]} == 1 ]]
phase tw61-h1 "$(( $(date +%s)+310 ))" "${first[0]}/results"
