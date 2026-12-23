#!/usr/bin/env bash
# Read-only on yyp, using the original Ascend user's PATH and runtime.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
F=$(realpath -e "$(dirname "$0")")
D=$(realpath -e "${1:?original evidence directory}")
r=$(dirname "$D")
pin() { echo "$2  $1" | sha256sum --quiet -c -; }
old="$D/tw135-replay.QgI0Zqu4"
fail="$r/tw135-r1.IZmnTEji"
pin "$old/launch.sha256" 9de355b15b04332688c3de86f54122999cb67baa56c8ace371f99200cdeb1c08
(cd "$old";sha256sum --quiet -c launch.sha256;grep -qx '2393475 706791729' relay135/identity;grep -qx 1 relay135/exit)
pin "$fail/SHA256SUMS" 7a8951d13f2ed60ffe724cd39f8db9f4a8a341541dec33dcc401392b181b2802
(cd "$fail";sha256sum --quiet -c SHA256SUMS;grep -qx 1 exit_code;test ! -e Aobs;grep -q 'MAIN scope or non-plugin environment' stderr.log)
J="$D/tw135-replay.Jobj2CCR"
O="$r/tw135-r2.jMOS6pNU"
cd "$J"
pin launch.sha256 dafe712a758c549578c9eccbcc5104c31e98b48304a3855ab7c5d152ec65095d
sha256sum --quiet -c launch.sha256
for f in *.py;do cmp "$f" "$F/$f";done
# This staged relay lost the second dollar when templated. Keep the failed
# identity line intact. Bind its original bytes and the separate /proc check.
pin relay135.sh 48033a2d91facaa078c6905c7813c5a20847260c06106182f46e183d70717963
pin recovered-identity.json 9e4b9ca05dea484df6a5c330f11cb2cac600d11c19e3f355bb66606bbdc8ffa6
test "$(cat relay135/identity)" = '$ '
test "$(awk '{print $1,$22}' "$O/owner.procstat")" = '2394233 706823390'
grep -qx 0 "$O/exit_code"
python3 -B - "$F" "$r" <<'PY'
from pathlib import Path
import json,sys
x=json.loads(Path("recovered-identity.json").read_bytes())
if x["pid_and_start"]!=[2393701,706805739] or x["stage"]!=Path.cwd().name:
    raise ValueError("identity")
base=Path(sys.argv[2])/".main-state"
for job,code in (("tp4-tw135-r1._6fjiku2",1),("tp4-tw135-r2.tflmfa1v",0)):
    folder=base/job
    if json.loads((folder/"native_exit.json").read_bytes())["status"]!=code:
        raise ValueError(job)
    if json.loads((folder/"admission.json").read_bytes())["boot_id"]!=x["boot"]:
        raise ValueError("boot")
p=Path(sys.argv[1])/"relay135.sh"
a=Path("relay135.sh").read_text().splitlines()
b=p.read_text().splitlines()
i=next(k for k,t in enumerate(a) if t.endswith("> relay135/identity"))
if a[:i]!=b[:i] or a[i+1:]!=b[i+3:] or '"/proc/$$/stat"' not in b[i] or '"$$" "$ticks"' not in b[i+2]:
    raise ValueError("relay beyond identity repair")
PY
pin "$O/SHA256SUMS" da8bd836bc0bd4028ebd9cfed89295cab9f7eca47b915c4c3c95baa2f0b90d3d
pin owner.evidence 0504bd69420e60314130ffa5cd5ae869247b907de39a25637efbf790f7f826d1
pin audit.json 03cc44a8f44d71b83d90f786d7d9335c241171cdc6527292ed0427cab007ef74
(cd "$O"
 sha256sum --quiet -c SHA256SUMS
 sha256sum --quiet -c "$J/owner.evidence"
 find . -type f -print0 |LC_ALL=C sort -z|xargs -0 sha256sum |cmp - "$J/owner.evidence")
grep -qx 0 relay135/exit
grep -qx 0 audit-exit
export PYTHONPATH="$J:$D/tw19wd:$D/tw22paper"
python3 -B native135.py plan "$D" | cmp - plan.json
python3 -B native135.py audit "$D" "$O" | cmp - audit.json
echo "S135 controlled native HTTP readback verified"
cd "$D/tw135-pair.1LKTi0oU"
pin launch.sha256 d98e8aeae1f8ddaa81ed8a8e7ad4a6afb82dec550720ba1da29530024976d002
sha256sum --quiet -c launch.sha256
cmp pair135.py "$F/pair135.py"
pin report.json 3a4ffeb9f8b61e7c269002a1f64e9c6352ba10b46dd60b2350fce97fb6c151f4
python3 -B pair135.py "$D" "$O" | cmp - report.json
echo "S135 native worker comparison verified"
