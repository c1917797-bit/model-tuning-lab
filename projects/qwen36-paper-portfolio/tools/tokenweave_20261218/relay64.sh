#!/usr/bin/env bash
# S64 paired Q32 request-local cache audit with the same S60 transport. Only MAIN obtains a device lease.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
r=$(dirname "${D:?}")
[[ "$#" == 0 ]]
J="$PWD"
H="$D/tw50-pool.BbVXhHoA"
N="$D/tw42-free.HZhvNSCt"
P="$D/tw47-proof.a1Rl7FRR"
[[ $(dirname "$J") == "$D" ]]
: "${ADMIT:?require MAIN}" "${PY:?require image python}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
sha256sum --quiet -c launch.sha256
mkdir relay64
printf '%s %s\n' "$$" "$(awk '{print $22}' "/proc/$$/stat")" > relay64/identity
exec >relay64/log 2>&1
trap 'rc=$?;date -u;echo "$rc" > "$J/relay64/exit"' EXIT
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
print(int(min(time.time()+9900,datetime.fromisoformat(x["utc_stop"]).timestamp()-180,
              time.time()+x["boottime_stop_seconds"]-time.clock_gettime(time.CLOCK_BOOTTIME)-180)))
PY
)


date -u
test -x "$PY"
entry=(env PYTHONPATH="$N:$P:$D/tw19wd:$D/tw22paper" python3 -B "$J/state64.py")
args=("$D/pressure02")
verify_sources(){
    echo "1b54de809382e63cd12907c897ba3fb92443e02631a8869c4574e7cd49f6b90e  $N/launch.sha256" |sha256sum --quiet -c -
    echo "03e92b9acdbcd1422e1abbf2d66eb6944d4275e2b654f718c67a483a6cb19177  $H/launch.sha256" |sha256sum --quiet -c -
    echo "d37222b393d126d39e9e8ab2075c3a9e4086b7a441df6fb4068157aefef490a4  $P/launch.sha256" |sha256sum --quiet -c -
    for stage in "$J" "$H" "$P" "$N";do (cd "$stage";sha256sum --quiet -c launch.sha256);done
}
verify_sources
prev="$D/tw63-span.wg5vYbOS"
echo "63e258ec1bbf0105dc09897a4fb0de947cb4df9b521a9d4ec2f22c92be9c4b34  $prev/launch.sha256" |sha256sum --quiet -c -
read -r pid ticks <"$prev/relay63/identity"
[[ "$pid $ticks" == "2154384 703190770" ]]
while [[ ! -s "$prev/relay63/exit" ]];do
    (( $(date +%s)+2860<until_utc )) || exit 75
    if ! [[ -O /proc/$pid/stat && $(awk '{print $22}' "/proc/$pid/stat") == "$ticks" ]];then
        sleep 3
        test -s "$prev/relay63/exit" || exit 76
        break
    fi
    sleep 10
done
# No inference / numerical dependencies between these two experiments.
# Wait through all of S63 and leave a full single-card interval after it.
grep -Eq '^[0-9]+$' "$prev/relay63/exit"
phase() {
    local role=$1 tag=$2 ready=$3 now info owner rc
    local -a owners code
    date -u
    verify_sources
    "${entry[@]}" plan "${args[@]}" | cmp - plan.json
    echo "$role not before $ready"
    while true;do
        [[ ! -e "$J/$role.start" ]]
        ! compgen -G "$r/$tag.*" || exit 74
        now=$(date +%s)
        ((now+2700<until_utc)) || exit 75
        if ((now<ready)) || [[ -e "$r/.main-state/tp4.json" ]];then sleep 6;continue;fi
        if ! info=$(timeout 20s npu-smi info) || [[ $(grep -Ec 'No running processes found in NPU [2345][[:space:]]' <<<"$info") != 4 ]];then
            sleep 7
            continue
        fi
        verify_main
        verify_sources
        rc=0
        date -u
        python3 -B "$ADMIT" --config "$r/YYP_LEASE_CONFIG.json" --wait-seconds 105 tp4 "$tag" -- \
            timeout -k 90s 2220s "${entry[@]}" run "${args[@]}" "$role" || rc=$?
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
    "${entry[@]}" audit "${args[@]}" "$role" "$owner" > "$role.json" || rc=$?
    echo "$rc" > "$role.exit"
    [[ "$rc" == 0 || "$rc" == 2 ]] || exit "$rc"
    sha256sum "$role.json" "$role.start" "$role.evidence"
    set +e
    "${entry[@]}" audit "${args[@]}" "$role" "$owner" | cmp - "$role.json"
    code=("${PIPESTATUS[@]}")
    set -e
    [[ "${code[*]}" == "$rc 0" ]] || exit 78
    date -u
    if ((rc!=0));then exit "$rc";fi
}
phase Aobs tw64-r1a "$(( $(stat -c %Y "$prev/relay63/exit")+310 ))"
phase Bobs tw64-r1b "$(( $(date +%s)+310 ))"
