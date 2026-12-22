#!/usr/bin/env bash
# One B only after independently reopened S41 ordered gates. Reuse matching
# native SSE. This diagnostic can never count as a formal round.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
Y=$PWD
D=$(realpath "${D:?}")
r=$(dirname "$D")
W="$D/tw38-oracle.PYEzbwtI"
S="$W/site"
H="$D/tw41-cache.7FXX4Eoi"
N="$D/tw42-free.HZhvNSCt"
[[ $(dirname "$Y") == "$D" && "$#" == 1 && "$1" =~ ^tw43-m[0-9]+$ ]]
tag=$1
: "${ADMIT:?require MAIN}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
sha256sum --quiet -c launch.sha256
mkdir relay_measure
printf '%s %s\n' "$$" "$(awk '{print $22}' "/proc/$$/stat")" > relay_measure/identity
exec >relay_measure/log 2>&1
trap 'rc=$?;date -u;echo "$rc" > relay_measure/exit' EXIT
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
print(int(min(time.time()+18100,datetime.fromisoformat(x["utc_stop"]).timestamp()-180,
              time.time()+x["boottime_stop_seconds"]-time.clock_gettime(time.CLOCK_BOOTTIME)-180)))
PY
)


entry=(python3 -B "$S/q64_live.py")
args=(--mode measure --helpers "$D/pressure02" --frozen "$D/natural-q64.QArrOr70/private/frozen.json" --lists "$Y" --verified "$r/tw38-lv.auRzbUnF")
observer=(env PYTHONPATH="$W:$D/tw22paper" python3 -B "$Y/measure41.py")
echo 'waiting for R before considering unobserved timing'
date -u
while [[ ! -s "$H/relay41/exit" ]];do
    (( $(date +%s)+2560<until_utc )) || exit 75
    sleep 12
done
if ! grep -qx 0 "$H/relay41/exit";then
    echo 'R or B failed, no model timing'
    exit 2
fi
echo 'waiting for the independent Q32 admission pair to release MAIN'
while [[ ! -s "$N/relay42/exit" ]];do
    (( $(date +%s)+2560<until_utc )) || exit 75
    sleep 12
done
grep -Eq '^[0-9]+$' "$N/relay42/exit"
ready=$(( $(stat -c %Y "$N/relay42/exit") + 310 ))
sha256sum --quiet -c launch.sha256
(cd "$S"; "${entry[@]}" plan "${args[@]}") | cmp - plan.json
python3 -B measure_gate43.py "$H" plan.json > gate.json
sha256sum gate.json
rc=0
"${observer[@]}" prior "$W" > prior.json || rc=$?
test "$rc" = 2
cmp prior.json initial-prior.json
while true;do
    ! compgen -G "$r/$tag.*" || exit 74
    now=$(date +%s)
    ((now+2130<until_utc)) || exit 75
    if ((now<ready)) || [[ -e "$r/.main-state/tp4.json" ]];then sleep 6;continue;fi
    if ! info=$(timeout 20s npu-smi info) || [[ $(grep -Ec 'No running processes found in NPU [2345][[:space:]]' <<<"$info") != 4 ]];then
        sleep 6
        continue
    fi
    verify_main
    sha256sum --quiet -c launch.sha256
    date -u
    rc=0
    (cd "$S";python3 -B "$ADMIT" --config "$r/YYP_LEASE_CONFIG.json" --wait-seconds 120 tp4 "$tag" -- \
        timeout -k 70s 1820s "${entry[@]}" run "${args[@]}") || rc=$?
    if ((rc==0));then break;fi
    if ((rc!=75)) || compgen -G "$r/$tag.*" >/dev/null;then exit "$rc";fi
    sleep 12
done
owners=("$r/$tag".*)
[[ ${#owners[@]} == 1 && -d "${owners[0]}" && ! -L "${owners[0]}" ]]
owner=${owners[0]}
grep -qx 0 "$owner/exit_code"
list="$Y/$(basename "$owner").evidence"
(cd "$owner";sha256sum --quiet -c SHA256SUMS
 find . -type f -print0 |LC_ALL=C sort -z|xargs -0 sha256sum > "$list"
 sha256sum --quiet -c "$list";sha256sum SHA256SUMS)
sha256sum "$list";date -u
rc=0
(cd "$S";"${entry[@]}" audit "${args[@]}" --owner "$owner") > http.json || rc=$?
[[ $rc == 0 || $rc == 2 ]]
echo "$rc" > http-exit
status=0
"${observer[@]}" audit "$W" "$owner" --lists "$Y" --report "$Y/http.json" --reports "$Y/checks" > verdict.json || status=$?
echo "$status" > verdict-exit
sha256sum http.json verdict.json
exit "$status"
