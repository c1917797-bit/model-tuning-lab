#!/usr/bin/env bash
# S50 ordered native capacity diagnostic. Only MAIN obtains a device lease.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
r=$(dirname "${D:?}")
[[ "$#" == 1 && $1 =~ ^tw50-r[0-9]+$ ]]
tag=$1
J="$PWD"
H="$D/tw41-cache.7FXX4Eoi"
N="$D/tw48-fusion.gNnauRpT"
U="$D/tw46-cap.peEoMEGs"
VV=$(dirname "$PY")/rootfs/vllm-workspace/vllm/vllm
W="$D/tw38-oracle.PYEzbwtI"
export W
[[ $(dirname "$J") == "$D" ]]
: "${ADMIT:?require MAIN}" "${PY:?require image python}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
sha256sum --quiet -c launch.sha256
mkdir relay50
printf '%s %s\n' "$$" "$(awk '{print $22}' "/proc/$$/stat")" > relay50/identity
exec >relay50/log 2>&1
trap 'rc=$?;date -u;echo "$rc" > relay50/exit' EXIT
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
print(int(min(time.time()+10500,datetime.fromisoformat(x["utc_stop"]).timestamp()-180,
              time.time()+x["boottime_stop_seconds"]-time.clock_gettime(time.CLOCK_BOOTTIME)-180)))
PY
)


date -u
test -x "$PY"
entry=(env PYTHONPATH="$H:$W:$D/tw19wd:$D/tw22paper" python3 -B "$J/blocks50.py")
args=(R --work "$W" --proof "$W/tw38-lv-proof.json" --pin cad33a1adc7b40c7c1b4847446be0dc7e97a1cfc5b1dfccaa536d476aef1f6e8 --candidate "$r/tw41-c3b.DLbb60jg")
grep -qx 1 "$H/relay41/exit"
grep -qx 0 "$H/tw41-c3b-exit"
verify_sources(){
    sha256sum --quiet -c launch.sha256
    echo "64a41e36ef4998feac5eaf7fb118f1c069001d71ae40bb0d73e49bebb066d244  $U/launch.sha256" |sha256sum --quiet -c -
    echo "34c2fd67148cecb7763ff49ad694a57073759b0fa67572a4270dc995b4acf8fc  $VV/v1/core/block_pool.py" |sha256sum --quiet -c -
    echo "2666c9f113584e52e7521058efd2c0d9598544559dc942d3a3da87001a3fedf2  $VV/v1/core/kv_cache_utils.py" |sha256sum --quiet -c -
    echo "ead004ca266419cd25f54a7aefc0e20e1eb046f363b7f5cc977e14f52ee44bb1  $VV/engine/arg_utils.py" |sha256sum --quiet -c -
    (cd "$H"; sha256sum --quiet -c launch.sha256)
    (cd "$N"; sha256sum --quiet -c launch.sha256)
    echo "980b980b489df3b7aaddfc57b5cfa9bd98aac79203ab0612273da575e7879ef8  $N/launch.sha256" |sha256sum --quiet -c -
    echo "3eecc9ac30064c0df8c11aa01dfb02ad7e4e350a0f512192c37fdbe1137cf721  $H/tw41-c3b-audit.json" |sha256sum --quiet -c -
    echo "b50e118edf5000b25e7ff8321c51b2fe67d7fb8f6b0cd06ffa4f8ce81e01f77c  $H/tw41-c3b.DLbb60jg.evidence" |sha256sum --quiet -c -
}
verify_sources
test "$(cat "$N/relay48/identity")" = '2122803 702243108'
test "$(cat "$U/relay46/identity")" = '2115811 702065005'
echo "awaiting S48 terminal"
while ! [[ -s "$N/relay48/exit" ]];do
    (( $(date +%s)+2680<until_utc )) || exit 75
    sleep 12
done
grep -Eq '^[0-9]+$' "$N/relay48/exit"
grep -qx 0 "$r/tw46-r1.3pQhVEel/exit_code"
grep -qx 2 "$U/relay46/exit"
echo "c9f8c542c5f894f753eaa97736bd5b7938bfb9c124a61c6a0877716a174fb6b0  $U/audit.json"|sha256sum --quiet -c -
grep -q 'NPU KV cache size: 710,612 tokens' "$r/tw46-r1.3pQhVEel/Aobs/server.stdout"
ready=$(( $(stat -c %Y "$N/relay48/exit") + 310 ))
echo "TP4 no earlier than $ready"
verify_sources
(cd "$r/tw41-c3b.DLbb60jg"
sha256sum --quiet -c SHA256SUMS
sha256sum --quiet -c "$H/tw41-c3b.DLbb60jg.evidence")
"${entry[@]}" plan "${args[@]}" | cmp - plan.json
while true;do
    ! compgen -G "$r/$tag.*" || exit 74
    now=$(date +%s)
    ((now+2620<until_utc)) || exit 75
    if ((now<ready));then sleep 1;continue;fi
    if [[ -e "$r/.main-state/tp4.json" ]];then sleep 10;continue;fi
    if ! info=$(timeout 20s npu-smi info) || [[ $(grep -Ec 'No running processes found in NPU [2345][[:space:]]' <<<"$info") != 4 ]];then
        sleep 6
        continue
    fi
    verify_main
    verify_sources
    date -u
    rc=0
    python3 -B "$ADMIT" --config "$r/YYP_LEASE_CONFIG.json" --wait-seconds 100 tp4 "$tag" -- \
        timeout -k 70s 2210s "${entry[@]}" run "${args[@]}" || rc=$?
    if ((rc==0));then break;fi
    if ((rc!=75)) || compgen -G "$r/$tag.*" >/dev/null;then exit "$rc";fi
    sleep 12
done
owners=("$r/$tag".*)
[[ ${#owners[@]} == 1 && -d "${owners[0]}" && ! -L "${owners[0]}" ]]
owner=${owners[0]}
grep -qx 0 "$owner/exit_code"
(cd "$owner";sha256sum --quiet -c SHA256SUMS;sha256sum SHA256SUMS)
list="$J/$(basename "$owner").evidence"
(cd "$owner";find . -type f -print0 |LC_ALL=C sort -z|xargs -0 sha256sum > "$list"
sha256sum --quiet -c "$list")
sha256sum "$list"
date -u
rc=0
"${entry[@]}" audit "${args[@]}" --owner "$owner" > audit.json || rc=$?
echo "$rc" > audit-exit
sha256sum audit.json
date -u
exit "$rc"
