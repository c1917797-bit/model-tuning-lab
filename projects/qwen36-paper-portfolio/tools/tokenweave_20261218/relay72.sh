#!/usr/bin/env bash
# S72 Q32 stock control. Retain the original S69 A and B. Only MAIN obtains a device lease.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
r=$(dirname "${D:?}")
[[ "$#" == 0 ]]
J="$PWD"
K="$D/tw69-fia.vaTsC2S9"
[[ $(dirname "$J") == "$D" ]]
: "${ADMIT:?require MAIN}" "${PY:?require image python}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
sha256sum --quiet -c launch.sha256
mkdir relay72
printf '%s %s\n' "$$" "$(awk '{print $22}' "/proc/$$/stat")" > relay72/identity
exec >relay72/log 2>&1
trap 'rc=$?;date -u;echo "$rc" > "$J/relay72/exit"' EXIT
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
entry=(env PYTHONPATH="$K:$D/tw42-free.HZhvNSCt:$D/tw47-proof.a1Rl7FRR:$D/tw19wd:$D/tw22paper" python3 -B "$J/entry72.py")
args=("$D")
verify_sources() {
    (cd "$J";sha256sum --quiet -c launch.sha256)
    (cd "$K"
    sha256sum --quiet -c - <<'HASH'
a413ab917163df8ee318a0e83f748315625352c9e0abbfe0dbbf49caa6b9c936  launch.sha256
68594023933768acd2bd348f0ccbcce3031b69762e5ffd6c0dfdfea8e37b0a20  Aobs.evidence
602c7a233e46c503c8100dc0da152e6f7acb3effa2d8b2cbcc0978ba0b2ae1a8  Bobs.evidence
HASH
    sha256sum --quiet -c launch.sha256)
    (cd "$r/tw69-f1a.DwFzXn27";sha256sum --quiet -c "$K/Aobs.evidence")
    (cd "$r/tw69-f1b.rzj14RAU";sha256sum --quiet -c "$K/Bobs.evidence")
}
verify_sources
prev="$D/tw71-cycles.6JbWRMQw"
echo "52c0ef26448b1b2fc3dc08e0f1809765f25d063547f42ebb7dee67377b972723  $prev/launch.sha256" |sha256sum --quiet -c -
read -r pid ticks <"$prev/relay71/identity"
[[ "$pid $ticks" == "2186259 703694445" ]]
while [[ ! -s "$prev/relay71/exit" ]];do
    (( $(date +%s)+2860<until_utc )) || exit 75
    if ! [[ -O /proc/$pid/stat && $(awk '{print $22}' "/proc/$pid/stat") == "$ticks" ]];then
        sleep 3
        test -s "$prev/relay71/exit" || exit 76
        break
    fi
    sleep 10
done
# No inference / numerical dependencies between these two experiments.
# Wait through all of S71 and leave a full single-card interval after it.
grep -Eq '^[0-9]+$' "$prev/relay71/exit"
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
            timeout -k 90s 2220s "${entry[@]}" run "${args[@]}" || rc=$?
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
    "${entry[@]}" audit "${args[@]}" "$owner" > "$role.json" || rc=$?
    echo "$rc" > "$role.exit"
    [[ "$rc" == 0 || "$rc" == 2 ]] || exit "$rc"
    sha256sum "$role.json" "$role.start" "$role.evidence"
    set +e
    "${entry[@]}" audit "${args[@]}" "$owner" | cmp - "$role.json"
    code=("${PIPESTATUS[@]}")
    set -e
    [[ "${code[*]}" == "$rc 0" ]] || exit 78
    date -u
    if ((rc!=0));then exit "$rc";fi
}
phase R tw72-p32 "$(( $(stat -c %Y "$prev/relay71/exit")+310 ))"
