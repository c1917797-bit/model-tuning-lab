#!/usr/bin/env bash
# S130. One Q32 numerical diagnostic. Enforce release time before TP4.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
Y=$PWD
D=$(realpath "${D:?}")
r=$(dirname "$D")
[[ $(dirname "$Y") == "$D" && "$#" == 2 && "$1" =~ ^tw130-v[0-9]+$ ]]
tag=$1
: "${ADMIT:?require MAIN}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
echo "$2  launch.sha256"|sha256sum --quiet -c -
sha256sum --quiet -c launch.sha256
mkdir relay130
printf '%s %s\n' "$$" "$(awk '{print $22}' "/proc/$$/stat")" > relay130/identity
exec >relay130/log 2>&1
trap 'rc=$?;date -u;echo "$rc" > "$Y/relay130/exit"' EXIT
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


T="$D/tw130c32.${Y##*.}"
parent="$D/tw26c32"
prev="$D/tw128-hold.LgWxcHFU/relay128"
[[ "$2" =~ ^[a-f0-9]{64}$ ]]
echo "f754843e9ee60c8b78f9967181201033b069b27dff83ce7b16b14d4e388a36a3  $r/tw128-p2.e6Wna66x/SHA256SUMS"|sha256sum --quiet -c -
grep -qx 0 "$r/tw128-p2.e6Wna66x/exit_code"
grep -qx '2386000 706495705' "$prev/identity"
grep -qx 0 "$prev/exit"
read -r pid ticks <"$prev/identity"
[[ ! -e "/proc/$pid/stat" || $(awk '{print $22}' "/proc/$pid/stat") != "$ticks" ]]
ready=$(( $(stat -c %Y "$prev/exit")+310 ))
check_site() {
    verify_main
    (cd "$Y";sha256sum --quiet -c launch.sha256)
    python3 -B "$Y/site130.py" check "$parent" "$T" |cmp - "$Y/plan.json"
}
check_site
cd "$T"
date -u
unset PYTHONPATH
python3 -B mp_run.py plan "$D/pressure02" verify.json > "$tag-plan.json"
echo "not before $ready"
while true; do
    ! compgen -G "$r/$tag.*" || exit 74
    now=$(date +%s)
    ((now+2350<until_utc)) || exit 75
    if ((now<ready)) || [[ -e "$r/.main-state/tp4.json" ]];then sleep 6;continue;fi
    if ! info=$(timeout 20s npu-smi info) || [[ $(grep -Ec 'No running processes found in NPU [2345][[:space:]]' <<<"$info") != 4 ]];then
        sleep 6
        continue
    fi
    check_site
    date -u
    rc=0
    python3 -B "$ADMIT" --config "$r/YYP_LEASE_CONFIG.json" --wait-seconds 120 tp4 "$tag" -- \
        timeout -k 95s 1920s python3 -B "$T/mp_run.py" run "$D/pressure02" "$T/verify.json" || rc=$?
    if ((rc==0));then break;fi
    if ((rc!=75)) || compgen -G "$r/$tag.*" >/dev/null;then exit "$rc";fi
    sleep 12
done
owners=("$r/$tag".*)
[[ ${#owners[@]} == 1 && -d "${owners[0]}" && ! -L "${owners[0]}" ]]
owner=${owners[0]}
grep -qx 0 "$owner/exit_code"
list="$T/$(basename "$owner").evidence"
(cd "$owner";sha256sum --quiet -c SHA256SUMS
 find . -type f -print0 |LC_ALL=C sort -z|xargs -0 sha256sum > "$list"
 sha256sum --quiet -c "$list";sha256sum SHA256SUMS)
sha256sum "$list";date -u
check_site
rc=0
python3 -B audit_mix.py "$D/pressure02" verify.json "$owner" > "$tag.json" || rc=$?
echo "$rc" > "$tag-http-exit"
((rc==0 || rc==2)) || exit "$rc"
python3 -B audit_live.py "$owner" "$tag.json" > "$tag-audit.json"
python3 -B vtc22_audit.py "$owner" "$tag-audit.json" > "$tag-extra.json"
cov=0
python3 -B "$Y/site130.py" coverage "$parent" "$T" --reports "$owner" \
    "$tag-audit.json" "$tag-extra.json" > "$tag-coverage.json" || cov=$?
echo "$cov" > "$tag-coverage-exit"
sha256sum "$tag"*.json
echo "HTTP=$rc coverage=$cov"
((cov==0)) || exit "$cov"
exit "$rc"
