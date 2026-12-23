#!/usr/bin/env bash
# CPU readback. Does not launch a server, acquire a lock or start another arm.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
D=$(dirname "$PWD")
J="$D/tw141-gsm.YlcM0f9R"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
mkdir grades
exec >grades/log 2>&1
trap 'rc=$?;date -u;echo "$rc" >grades/exit' EXIT
printf '%s %s\n' "$$" "$(awk '{print $22}' "/proc/$$/stat")" >grades/identity
echo "${1:?launch pin}  launch.sha256"|sha256sum --quiet -c -
sha256sum --quiet -c launch.sha256
read -r relay ticks <"$J/relay141/identity"
entry=(/usr/bin/python3.11 -B score141.py)
for side in A B; do
    date -u
    until grep -Fq "\"arm\": \"$side\"" "$J/relay141/log"; do
        [[ ! -e "$J/relay141/exit" && -e /proc/$relay/stat && $(awk '{print $22}' "/proc/$relay/stat") == "$ticks" ]]
        sleep 5
    done
    sha256sum --quiet -c launch.sha256
    "${entry[@]}" collect "$D" "$side" >"grades/$side.json"
    sha256sum "grades/$side.json"
done
"${entry[@]}" compare grades/A.json grades/B.json >grades/compare.json
(cd grades && sha256sum *.json >results.sha256 && sha256sum results.sha256)
