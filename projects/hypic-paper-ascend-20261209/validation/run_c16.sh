#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
root=$(dirname -- "$here")
plan="$root/hypic-v030-native-c32.nRyY1PyH/native/ENTRY_PLAN.json"
fixture=/home/chicaihong/ascend/hypic-paper-fp32-20261209.igpkv2sv/hypic_32k_tp4_manifest.json
arm=$1; tag=$2; site=$3; shift 3
[[ "$arm" =~ ^[AB]$ && "$tag" =~ ^hypic-c16[AB]-[[:alnum:]-]+$ ]]
! compgen -G "$root/$tag.*" || exit 74
python3 -B - "$root/window.json" <<'PY'
from datetime import datetime, timezone
from pathlib import Path
import time, json, sys
c = json.loads(Path(sys.argv[1]).read_bytes())
if not (c["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip() and c["exclusive"]
        and c["physical_npu"] == [2,3,4,5] and c["logical_npu"] == [0,1,2,3]
        and time.clock_gettime(time.CLOCK_BOOTTIME)+3600 < c["boottime_stop_seconds"]
        and datetime.now(timezone.utc).isoformat() < "2026-12-19T10:03:05"):
    raise SystemExit("lease changed")
PY
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
cd "$here"
set -o noclobber
python3 -B c16_reload.py "$arm" "$plan" "$fixture" "$site" --plan-only "$@" > "$tag-plan.json"
sha256sum c16_reload.py hypic_c16_client.py "$tag-plan.json" > "$tag-sha256"
exec bash "$root/main-device-stage.sh" "$tag" timeout -k 90s 3000s \
    python3 -B "$here/c16_reload.py" "$arm" "$plan" "$fixture" "$site" "$@"
