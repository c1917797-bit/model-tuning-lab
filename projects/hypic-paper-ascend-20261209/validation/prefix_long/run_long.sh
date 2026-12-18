#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
root=$(dirname -- "$(dirname -- "$here")")
arm=$1; tag=$2; shift 2
[[ "$arm" =~ ^(A|B)$ && "$tag" =~ ^hauto-$arm-[[:alnum:]-]+$ ]]
! compgen -G "$root/$tag.*" || exit 74
plan=$root/hypic-v030-native-c32.nRyY1PyH/native/ENTRY_PLAN.json
python3 -B - "$root/window.json" <<'PY'
from datetime import datetime, timezone
from pathlib import Path
import time, json, sys
c = json.loads(Path(sys.argv[1]).read_bytes())
if not (c["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip() and c["exclusive"]
        and c["physical_npu"] == [2,3,4,5] and c["logical_npu"] == [0,1,2,3]
        and time.clock_gettime(time.CLOCK_BOOTTIME)+4500 < c["boottime_stop_seconds"]
        and datetime.now(timezone.utc).isoformat() < "2026-12-19T09:48:05"):
    raise SystemExit("lease changed")
PY
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
cd "$here"
admit=${YYP_MAIN_ADMIT:?set path to main_admit.py}
exec python3 -B "$admit" --config "$root/YYP_LEASE_CONFIG.json" --wait-seconds 1800 tp4 "$tag" -- timeout -k 90s 2400s \
    python3 -B "$here/hypic_auto_service.py" "$arm" "$plan" "$@"
