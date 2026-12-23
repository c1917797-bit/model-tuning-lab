#!/usr/bin/env bash
# S96 is intentionally not a throughput trial.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
r=$(dirname "${D:?}")
[[ $# == 1 && $1 =~ ^[a-f0-9]{64}$ && $(dirname "$PWD") == "$D" ]]
echo "$1  launch.sha256"|sha256sum --quiet -c -
sha256sum --quiet -c launch.sha256
echo "58d9b7e0f927a409ac5b12d5b5c6e233b68294adaa60cd0076bf963e8c2a1596  $ADMIT"|sha256sum --quiet -c -
(
  cd "$r/tw94-f1-r0.physical-2.whobApdG"
  echo "b88560b8ed277d7bae68b0648feffcede377863de6b5e2e568c7d26ce8f25ebd  SHA256SUMS"|sha256sum --quiet -c -
  sha256sum --quiet -c SHA256SUMS
  grep -qx 1 exit_code
  grep -Fq 'aclnnChunkGatedDeltaRuleFwdGetWorkspaceSize failed: 161002' stderr.log
)
mkdir relay96
printf '%s %s\n' "$$" "$(awk '{print $22}' "/proc/$$/stat")" > relay96/identity
exec >relay96/log 2>&1
trap 'rc=$?;date -u;echo "$rc" > relay96/exit' EXIT
date -u
test ! -e "$r/.main-state/tp4.json"
! compgen -G "$r/tw96-detail.*" || exit 74
info=$(timeout 20s npu-smi info)
grep -Eq 'No running processes found in NPU 2[[:space:]]' <<<"$info"
manifest=$(python3 -B -c "import json;print(json.load(open('parent.json'))['timing79'][0]['event_sha256'])")
source="$r/tw79-fla.fXEk5QGu/Bobs/private79-r0"
python3 -B fla94.py "$source" 0 "$manifest" --inspect
unset ASCEND_RT_VISIBLE_DEVICES
exec_rc=0
python3 -B "$ADMIT" --config "$r/YYP_LEASE_CONFIG.json" single tw96-detail 2 150 -- \
    bash "$PWD/worker96.sh" "$PY" "$source" 0 "$manifest" "$D" || exec_rc=$?
owners=("$r"/tw96-detail.physical-2.*)
[[ ${#owners[@]} == 1 ]]
(cd "${owners[0]}";grep -qx "$exec_rc" exit_code;sha256sum --quiet -c SHA256SUMS;sha256sum SHA256SUMS)
exit "$exec_rc"
