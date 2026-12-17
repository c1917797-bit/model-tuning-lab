#!/usr/bin/env bash
# On the leased yyp checkout only. Refuse duplicate runs and occupied devices.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
root=$(dirname -- "$here")
plan="$root/hypic-v030-native-c32.nRyY1PyH/native/ENTRY_PLAN.json"
site="$root/hypic-plugin-engineering/iso05/site"
fixture=/home/chicaihong/ascend/hypic-paper-fp32-20261209.igpkv2sv/hypic_32k_tp4_manifest.json
validation=/home/chicaihong/ascend/qwen36-resume.61jWrLqC/model-tuning-lab/projects/hypic-paper-ascend-20261209/validation
prior="$root/hypic-pairs61-v1"
cd "$here"
set -o noclobber
printf '%s\n' "$$" > launch.pid
cat "/proc/$$/stat" > launch.procstat
exec >>launch.log 2>&1
date -u
sha256sum *.py > launch.sha256
for arm in A B; do
    ! compgen -G "$root/hypic-reload62-$arm.*" || exit 74
    ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python3 -B reload_hypic_v2p2.py "$arm" "$plan" "$fixture" "$site" --plan-only > "$arm-effective-plan.json"
done
PYTHONPATH="$validation" python3 -B - "$prior" <<'PY'
from pathlib import Path
import sys, json, hashlib
from audit_hypic_34 import UPSTREAM, MODEL
d = Path(sys.argv[1])
if not json.loads((d/"result.json").read_bytes())["valid_campaign"]:
    raise SystemExit("prior owner not closed")
base = Path('/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk/rootfs/vllm-workspace/vllm-ascend/vllm_ascend')
paths = dict(runner="worker/model_runner_v1.py", worker="worker/worker.py", gdn="ops/gdn.py",
             builder="ops/gdn_attn_builder.py")
for k, path in paths.items():
    if hashlib.sha256((base/path).read_bytes()).hexdigest() != UPSTREAM[k]:
        raise SystemExit("unexpected framework file "+k)
model = Path('/home/chicaihong/ascend/qwen38-runtime.gnYVlVHs/model')
if hashlib.sha256((model/"config.json").read_bytes()).hexdigest() != MODEL:
    raise SystemExit("model config changed")
print("pinned worker, runner, GDN and builder pass")
PY
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
python3 -B observe_hypic_reload.py "$root" "$site" > observe.log 2>&1 &
watch=$!
trap 'if kill -0 "$watch" 2>/dev/null; then kill "$watch" 2>/dev/null || true; fi' EXIT
for arm in A B; do
    date -u
    sha256sum --quiet -c launch.sha256
    python3 -B - "$root/window.json" <<'PY'
from datetime import datetime, timezone
from pathlib import Path
import time, json, sys
c = json.loads(Path(sys.argv[1]).read_bytes())
if not (c["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip() and c["exclusive"]
        and c["physical_npu"] == [2,3,4,5] and c["logical_npu"] == [0,1,2,3]
        and time.clock_gettime(time.CLOCK_BOOTTIME)+2100 < c["boottime_stop_seconds"]
        and datetime.now(timezone.utc).isoformat() < "2026-12-19T10:28:05"):
    raise SystemExit("lease changed")
PY
    ! compgen -G "$root/hypic-reload62-$arm.*" || exit 74
    echo starting "$arm"
    bash "$root/main-device-stage.sh" "hypic-reload62-$arm" timeout -k 90s 1800s \
        python3 -B "$here/reload_hypic_v2p2.py" "$arm" "$plan" "$fixture" "$site"
    dirs=("$root/hypic-reload62-$arm".*)
    test "${#dirs[@]}" -eq 1
    (cd "${dirs[0]}" && sha256sum --quiet -c SHA256SUMS && grep -qx 0 exit_code)
    echo completed "$arm"
done
wait "$watch"
trap - EXIT
PYTHONPATH="$validation" python3 -B audit_hypic_v2p2_reload.py "$root"/hypic-reload62-A.* "$root"/hypic-reload62-B.* "$fixture" > audit.json
sha256sum audit.json *-effective-plan.json *-live.json
date -u
