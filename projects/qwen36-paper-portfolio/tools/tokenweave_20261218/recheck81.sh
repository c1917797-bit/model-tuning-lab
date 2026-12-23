#!/usr/bin/env bash
# Read-only yyp recheck. No service, model, tensor extraction or device access.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
F=$(realpath -e "$(dirname "$0")")
D=$(realpath -e "${1:?pass the original evidence directory D}")
r=$(dirname "$D")
J="$D/tw81-quad.mvvpcBDb"
E="$D/tw81-cpu.aFQq4gGP"
O="$r/tw81-p1.35lReqli"
cd "$J"
sha256sum --quiet -c - <<CHECK
8660c977d646d71b737fc4aac25911a0a1b3a11143860b7ed1296dde38afc986  launch.sha256
05e7567d4045b95f506f6b957f719628b72f69e1b0ed92aef226449decd06d0b  $E/audit.json
3da708c64d4cff5e25b8b1dd66ec47e8bdb485ed72c33a8579370106f33a67d9  $O/SHA256SUMS
20bf9848bddabf40cf1043d12f48aa0074325e978ad107da01a62994b4c1516f  audit.json
CHECK
sha256sum --quiet -c launch.sha256
(cd "$O";sha256sum --quiet -c SHA256SUMS;grep -qx 0 exit_code)
for f in cross26.py flow81.py quad81.py relay81.sh trial81.py trial81_owner.sh; do
    cmp "$f" "$F/$f"
done
grep -qx 2 relay81/exit
grep -qx 2 audit-exit
PYTHONPATH="$D/tw32chain.T1Lr09qH:$D/tw19depth6" python3 -B quad81.py --check "$E/audit.json" | cmp - "$E/audit.json"
echo "S81 confirmed 449 geometries"
pin=f8cbc981f9fb07f8d9182e26de5d75a5eadc5044ec68fcaf3b1bea739bb45911
bash trial81_owner.sh plan "$D" | cmp - plan.json
set +e
bash trial81_owner.sh audit "$D" "$pin" "$O/results" | cmp - audit.json
rc=("${PIPESTATUS[@]}")
set -e
[[ "${rc[*]}" == "2 0" ]]
python3 -B - "$O/results" <<'PY'
import json,sys
from pathlib import Path
from statistics import median
from math import isclose, isfinite
x=json.loads(Path("audit.json").read_bytes())
r=[json.loads((Path(sys.argv[1])/f"rank-{i}.json").read_bytes()) for i in range(4)]
if x["exact_chain_checks"]!=2272 or x["passed_frames"]!=0 or x["model_claim"]:
    raise ValueError("S81 decision")
for j,f in enumerate(x["frames"]):
    a=f["pairs"]["Z_vs_C"]
    for clock,key in (("wall","wall_ms"),("device","burst_ms")):
        values=[]
        for i in range(2,14):
            rows=[p["frames"][4+j]["samples"][i] for p in r]
            c,z=[max(row["values"][arm][key] for row in rows)/6 for arm in "CZ"]
            if not (isfinite(c) and isfinite(z) and 0<c<z):
                raise ValueError("unexpected time")
            values.append(c-z)
        if not (a[clock]["wins"]==0 and
                isclose(median(values),a[clock]["paired_ms_saved"],rel_tol=1e-10)):
            raise ValueError("inconsistent clock")
    print(f["rows"],"paired ms saved",*(round(a[k]["paired_ms_saved"],6) for k in ("wall","device")))
PY
echo "S81 reproduced the four-rank numerical match and 48 paired slowdowns"
