#!/usr/bin/env bash
# A and S38 B run separately. No long-run performance credit.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
Y=$PWD
D=$(realpath "${D:?}")
r=$(dirname "$D")
[[ $(dirname "$Y") == "$D" && "$#" == 1 && "$1" =~ ^tw136-q[0-9]+$ ]]
tag=$1
: "${ADMIT:?require MAIN}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
sha256sum --quiet -c launch.sha256
mkdir relay136
printf '%s %s\n' "$$" "$(awk '{print $22}' "/proc/$$/stat")" > relay136/identity
exec >relay136/log 2>&1
trap 'rc=$?;date -u;echo "$rc" > relay136/exit' EXIT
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
print(int(min(time.time()+7400,datetime.fromisoformat(x["utc_stop"]).timestamp()-180,
              time.time()+x["boottime_stop_seconds"]-time.clock_gettime(time.CLOCK_BOOTTIME)-180)))
PY
)


entry=(python3 -B "$Y/quality136.py")
phase() {
  local arm="$1" tag="$2" ready="$3" now info rc owner list
  date -u
  sha256sum --quiet -c launch.sha256
  "${entry[@]}" plan "$D" | cmp - plan.json
  echo "phase $arm not before $ready"
  while true;do
    ! compgen -G "$r/$tag.*" || exit 74
    now=$(date +%s)
    ((now+2000<until_utc)) || exit 75
    if ((now<ready)) || [[ -e "$r/.main-state/tp4.json" ]];then sleep 6;continue;fi
    if ! info=$(timeout 20s npu-smi info) || [[ $(grep -Ec 'No running processes found in NPU [2345][[:space:]]' <<<"$info") != 4 ]];then
        sleep 6
        continue
    fi
    verify_main
    sha256sum --quiet -c launch.sha256
    date -u
    rc=0
    python3 -B "$ADMIT" --config "$r/YYP_LEASE_CONFIG.json" --wait-seconds 120 tp4 "$tag" -- \
        timeout -k 95s 1410s "${entry[@]}" run "$D" "$arm" || rc=$?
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
  "${entry[@]}" audit "$D" "$arm" "$owner" > "$arm.json"
  sha256sum "$arm.json";cat "$arm.json"
}
phase A "${tag}a" "$(( $(stat -c %Y "$D/tw135-replay.Jobj2CCR/relay135/exit")+310 ))"
phase B "${tag}b" "$(( $(date +%s)+310 ))"
