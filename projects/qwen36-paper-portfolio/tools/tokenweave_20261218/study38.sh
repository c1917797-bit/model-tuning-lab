#!/usr/bin/env bash
# Q64 diagnostic owners. One TP4 request per stage, no application lock.
# Usage: bash study38.sh {plan,run,recheck} {A,B,R}
# W is a dedicated child of the evidence directory D. run also requires
# ADMIT pointing to the existing MAIN scheduler, not a local replacement.
set -eCuo pipefail
umask 077
action=$1
phase=$2
case "$action" in plan|run|recheck) ;; *) exit 64 ;; esac
case "$phase" in
 A) tag=tw38-statea; prev=tw38-lv ;;
 B) tag=tw38-stateb; prev=tw38-statea ;;
 R) tag=tw38-stater; prev=tw38-stateb ;;
 *) exit 64 ;;
esac
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
D=$(realpath "${D:?}")
W=$(realpath "${W:?}")
test "$(dirname "$W")" = "$D"
r=$(dirname "$D")
cd "$W"
sha256sum --quiet -c - <<'HASH'
82a667c244ccdb4c5e8266ba707790cb3e5f2f6ccd1ce3ba98e9463f87ed1983  proof38.py
27a42eda51a97c1485c0bea3d45f8104c5cae670e332d523c0919cf50a976540  state38.py
bf03e1fd8cb7f337f982c2c3b8432b508d1ff8b99520e5ed8318888e6428c351  observe38.py
10380846f5a36b970b8248208f7f2c136a1ab5eab864dc11ec7573d40cf0344c  oracle38.py
789d5800618ab756c385071e702cd3b35c29a7d213c7bff04325f76c8f8bde19  select37.py
d4e37573a5dc588bfaa16c9ab2d2ef29c5f6435c0793623829b3fff701387465  pack33.py
HASH
python3 -B oracle38.py check "$D/tw26c64" "$W/site" |cmp - site.initial
one() {
    local entries=("$r/$1".*)
    [[ ${#entries[@]} == 1 && -d "${entries[0]}" && ! -L "${entries[0]}" ]] || return 1
    grep -qx 0 "${entries[0]}/exit_code" || return 1
    printf '%s\n' "${entries[0]}"
}
entry=(env PYTHONPATH="$D/tw19wd:$W:$D/tw22paper" python3 -B "$W/observe38.py")
args=("$phase" --work "$W")
extra=()
if [[ $phase != A ]];then
    : "${PROOF_PIN:?supply verified proof digest}"
    args+=(--proof "$W/tw38-lv-proof.json" --pin "$PROOF_PIN")
    if [[ $phase == B ]];then
        control=$(one tw38-statea)
        grep -qx 0 tw38-statea-exit
        extra+=(--control "$control")
    else
        source_owner=$(one tw38-stateb)
        grep -Eq '^(0|2)$' tw38-stateb-exit
        args+=(--candidate "$source_owner")
    fi
fi
verify_main() {
    echo "58d9b7e0f927a409ac5b12d5b5c6e233b68294adaa60cd0076bf963e8c2a1596  $ADMIT"|sha256sum --quiet -c -
}
plan() { "${entry[@]}" plan "${args[@]}"; }
audit() { "${entry[@]}" audit "${args[@]}" --owner "$owner" "${extra[@]}"; }
if [[ $action == plan ]];then
    if [[ -n ${ADMIT:-} ]];then verify_main;fi
    plan
    exit 0
fi
if [[ $action == recheck ]];then
    owner=$(one "$tag")
    list="$W/$(basename "$owner").evidence"
    (cd "$owner";sha256sum --quiet -c SHA256SUMS;sha256sum --quiet -c "$list"
     find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | cmp - "$list")
    plan | cmp - "$tag-plan.json"
    verify() {
        local rc=0
        audit || rc=$?
        [[ $rc == 0 || $rc == 2 ]] && grep -qx "$rc" "$tag-exit"
    }
    verify | cmp - "$tag-audit.json"
    sha256sum "$tag-plan.json" "$tag-audit.json" "$list"
    exit 0
fi

# The live scheduler owns authorization and resource claims. This earlier
# deadline includes time in the queue, the model and capture cleanup.
: "${ADMIT:?MAIN path required}"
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
previous=$(one "$prev")
ready=$(( $(stat -c %Y "$previous/exit_code") + 45 ))
! compgen -G "$r/$tag.*" || exit 74
for suffix in plan.json audit.json started exit;do test ! -e "$tag-$suffix";done
date -u > "$tag-started"
plan > "$tag-plan.json"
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
list="$W/$(basename "$owner").evidence"
(cd "$owner";sha256sum --quiet -c SHA256SUMS
 find . -type f -print0 |LC_ALL=C sort -z|xargs -0 sha256sum > "$list"
 sha256sum --quiet -c "$list";sha256sum SHA256SUMS)
sha256sum "$list";date -u
rc=0
audit > "$tag-audit.json" || rc=$?
echo "$rc" > "$tag-exit"
sha256sum "$tag-audit.json";date -u
exit "$rc"
