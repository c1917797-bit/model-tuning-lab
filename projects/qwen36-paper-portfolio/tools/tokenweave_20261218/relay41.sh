#!/usr/bin/env bash
# One finite B -> R diagnostic with a fresh MAIN admission for each arm.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
[[ "$1" =~ ^tw41-c[0-9]+$ ]]
mkdir relay41
printf '%s %s\n' "$$" "$(awk '{print $22}' "/proc/$$/stat")" > relay41/identity
exec >relay41/log 2>&1
trap 'rc=$?;date -u;echo "$rc" > relay41/exit' EXIT
sha256sum --quiet -c launch.sha256
for phase in B R;do
    date -u
    echo "start $phase"
    code=0
    bash study41.sh "$1" "$phase" || code=$?
    echo "$code" > "relay41/$phase.return"
    if ((code));then exit "$code";fi
    grep -qx 0 "$1${phase,,}-exit"
done
