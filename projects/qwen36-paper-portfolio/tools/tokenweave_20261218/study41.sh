#!/usr/bin/env bash
# Launch only from a new, source-pinned diagnostic helper directory.
# plan-B.json is the already inspected free B plan. R is computed from its
# actual sealed owner, never from a saved response, graph or historical order.
set -eCuo pipefail
umask 077
D=$(realpath "${D:?}")
W=$(realpath "${W:?}")
H=$(cd "$(dirname "$0")" && pwd -P)
r=$(dirname "$D")
cd "$H"
test "$(dirname "$H")" = "$D"
test "$W" = "$D/tw38-oracle.PYEzbwtI"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
: "${ADMIT:?MAIN path required}"
test "$#" = 2
prefix=$1
phase=$2
[[ $prefix =~ ^tw41-c[0-9]+$ ]]
[[ $phase == B || $phase == R ]]
tag="$prefix${phase,,}"
sha256sum --quiet -c launch.sha256
entry=(env PYTHONPATH="$W:$D/tw19wd:$D/tw22paper" python3 -B "$H/observe41.py")
args=("$phase" --work "$W" --proof "$W/tw38-lv-proof.json" --pin cad33a1adc7b40c7c1b4847446be0dc7e97a1cfc5b1dfccaa536d476aef1f6e8)
one() {
    local entries=("$r/$1".*)
    [[ ${#entries[@]} == 1 && -d "${entries[0]}" && ! -L "${entries[0]}" ]] || return 1
    grep -qx 0 "${entries[0]}/exit_code" || return 1
    printf '%s\n' "${entries[0]}"
}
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
print(int(min(time.time()+4150,datetime.fromisoformat(x["utc_stop"]).timestamp()-180,
              time.time()+x["boottime_stop_seconds"]-time.clock_gettime(time.CLOCK_BOOTTIME)-180)))
PY
)

! compgen -G "$r/$tag.*" || exit 74
for suffix in plan.json audit.json started exit;do test ! -e "$tag-$suffix";done
date -u > "$tag-started"
if [[ $phase == B ]];then
    ready=0
    cp -n plan-B.json "$tag-plan.json"
else
    prev="${prefix}b"
    previous=$(one "$prev")
    grep -qx 0 "$prev-exit"
    (cd "$previous";sha256sum --quiet -c SHA256SUMS;sha256sum --quiet -c "$H/$(basename "$previous").evidence")
    ready=$(( $(stat -c %Y "$previous/exit_code") + 310 ))
    args+=(--candidate "$previous")
    "${entry[@]}" plan "${args[@]}" > "$tag-plan.json"
fi
sha256sum "$tag-plan.json"
while true;do
    ! compgen -G "$r/$tag.*" || exit 74
    now=$(date +%s)
    ((now+2550<until_utc)) || exit 75
    if ((now<ready)) || [[ -e "$r/.main-state/tp4.json" ]];then sleep 5;continue;fi
    if ! info=$(timeout 20s npu-smi info) || [[ $(grep -Ec 'No running processes found in NPU [2345][[:space:]]' <<<"$info") != 4 ]];then
        sleep 6
        continue
    fi
    date -u
    rc=0
    python3 -B "$ADMIT" --config "$r/YYP_LEASE_CONFIG.json" --wait-seconds 120 tp4 "$tag" -- \
        timeout -k 70s 2210s "${entry[@]}" run "${args[@]}" || rc=$?
    if ((rc==0));then break;fi
    if ((rc!=75)) || compgen -G "$r/$tag.*" >/dev/null;then exit "$rc";fi
    sleep 12
done
owner=$(one "$tag")
list="$H/$(basename "$owner").evidence"
(cd "$owner";sha256sum --quiet -c SHA256SUMS
 find . -type f -print0 |LC_ALL=C sort -z|xargs -0 sha256sum > "$list"
 sha256sum --quiet -c "$list";sha256sum SHA256SUMS)
sha256sum "$list";date -u
rc=0
"${entry[@]}" audit "${args[@]}" --owner "$owner" > "$tag-audit.json" || rc=$?
echo "$rc" > "$tag-exit"
sha256sum "$tag-audit.json";date -u
exit "$rc"
