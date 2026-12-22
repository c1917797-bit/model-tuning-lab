#!/usr/bin/env bash
# Read-only on yyp. Do not start a new MAIN owner from this script.
set -euo pipefail
D=$(realpath -e "${1:?original evidence folder}")
F=$(realpath -e "$(dirname "$0")")
r=$(dirname "$D")
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
K="$D/tw69-fia.vaTsC2S9"
J="$D/tw72-check.KfPX3HKt"
sha256sum --quiet -c - <<CHECK
a413ab917163df8ee318a0e83f748315625352c9e0abbfe0dbbf49caa6b9c936  $K/launch.sha256
68594023933768acd2bd348f0ccbcce3031b69762e5ffd6c0dfdfea8e37b0a20  $K/Aobs.evidence
602c7a233e46c503c8100dc0da152e6f7acb3effa2d8b2cbcc0978ba0b2ae1a8  $K/Bobs.evidence
79bcda108558d3f4fb52cc77aa6e502f7f85c4473d7746f0a12ac15b475c1a3d  $J/launch.sha256
CHECK
for folder in "$K" "$J";do
    (cd "$folder" && sha256sum --quiet -c launch.sha256)
done
for name in entry72.py pool72.py focus71.py relay72.sh;do cmp "$J/$name" "$F/$name";done
(cd "$r/tw69-f1a.DwFzXn27" && sha256sum --quiet -c "$K/Aobs.evidence")
(cd "$r/tw69-f1b.rzj14RAU" && sha256sum --quiet -c "$K/Bobs.evidence")
export PYTHONPATH="$K:$D/tw42-free.HZhvNSCt:$D/tw47-proof.a1Rl7FRR:$D/tw19wd:$D/tw22paper"
cd "$J"
entry=(python3 -B "$J/entry72.py")
"${entry[@]}" plan "$D" | cmp - plan.json
echo "Q32 original pair inventories and control plan reproduced"
if [[ ! -s relay72/exit ]];then
    echo "No R terminal receipt. Check controller and MAIN separately."
    exit 0
fi
grep -Eq '^(0|2)$' relay72/exit
cmp relay72/exit R.exit
owners=("$r/tw72-p32".*)
[[ ${#owners[@]} == 1 && -d "${owners[0]}" && ! -L "${owners[0]}" ]]
owner=${owners[0]}
(cd "$owner";sha256sum --quiet -c SHA256SUMS
 sha256sum --quiet -c "$J/R.evidence"
 find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | cmp - "$J/R.evidence")
set +e
"${entry[@]}" audit "$D" "$owner" | cmp - R.json
code=("${PIPESTATUS[@]}")
set -e
[[ "${code[*]}" == "$(cat R.exit) 0" ]]
echo "R audit reproduced, original verdict $(cat R.exit)"
# Import the sealed service and S69 readers before the supplemental report.
PYTHONPATH="$J:$PYTHONPATH" python3 -B - "$D" "$F" "$owner" <<'PY'
from pathlib import Path
import sys
import entry72 as e
d, f, owner = map(Path, sys.argv[1:])
e.check(e.ROOT == d / "tw72-check.KfPX3HKt", "entry scope")
ctx, owners, plan = e.reference(d)
e.check(e.encoded(plan)==(e.ROOT/"plan.json").read_bytes(), "plan")
a, b = [e.parent.reopen(ctx[t],owners[t],t) for t in ("Aobs","Bobs")]
r = e.reopen_control(ctx[e.ROLE],owner)
sys.path.insert(0,str(f))
import maps72
e.check(Path(maps72.__file__).resolve().parent == f, "mapping reader")
source = {n:e.digest(e.ROOT/n) for n in ("R.json","R.start","R.evidence","launch.sha256")}
result = maps72.compare(a,b,r)
sys.stdout.buffer.write(e.encoded(dict(source=source, reader=e.digest(f/"maps72.py"),
    formal=False, numerical_gate_passed=False, maps=result)))
PY
