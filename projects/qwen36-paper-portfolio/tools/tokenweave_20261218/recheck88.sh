#!/usr/bin/env bash
# Read-only yyp recheck. No service, model, tensor extraction or device access.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
F=$(realpath -e "$(dirname "$0")")
D=$(realpath -e "${1:?pass the original evidence directory D}")
r=$(dirname "$D")
main_receipt(){
    echo "$2  $1/SHA256SUMS" |sha256sum --quiet -c -
    (cd "$1";sha256sum --quiet -c SHA256SUMS;grep -qx "$3" exit_code)
}
Q="$D/tw86-lanes.trcA2zfC"
cd "$Q"
sha256sum --quiet -c - <<CHECK
c00396d2f231943d00ae749729e1429cecc4c1a3e08977a6852c33ebd463b46e  pair86.py
849b406296681d0ed4a65d21eb00b0df55d22f2ee9dc96ffa723a77ed1356a88  report.json
CHECK
cmp pair86.py "$F/pair86.py"
PYTHONPATH="$D/tw76-split.aLxYNWPd" python3 -B pair86.py "$r/tw43-c1.NoiAPGH6" "$D/tw43-check.ZkyfGGwb/audit.json" | cmp - report.json
echo "S86 verified three projections on the sealed four-rank clocks"
cd "$D/tw87-v2.er23FB7H"
echo "5b523f1e12579098a96df69c8d38a8551d3251cd44ccd560d58b971e7d0faf50  launch.sha256" |sha256sum --quiet -c -
sha256sum --quiet -c launch.sha256
for f in *.py *.sh;do cmp "$f" "$F/$f";done
grep -qx 2 relay87/exit
python3 -B fia87.py --inspect |cmp - inspect.json
while read -r i name owner report audit;do
    p="$r/$name"
    main_receipt "$p" "$owner" 2
    echo "$report  $p/fia87.json"|sha256sum --quiet -c -
    a="relay87/audit-$i.json"
    python3 -B fia87.py --audit "$p/fia87.json" |cmp - "$a"
    echo "$audit  $a"|sha256sum --quiet -c -
done <<ROWS
0 tw87-h1-r0.physical-2.S7z7p42v 6aae96ffb956353270fe08c0f97e4b95588a47d0b3e2dcf1b876df4c34850551 1231a2de4ca55de78cedf828a43413f1f39f491df89a4a24128feaf588ddb2b5 843cadce47e28ccb7427bc88e0ee40cf1e539eadf80b2c2888deb70c772a8abc
1 tw87-h1-r1.physical-3.d6e88z8n 483b3f0988b881a3bbe40711ac556806ed088b046e55e31610768c946a80de95 021ea84ba1587867c81cfda7dcbab58b1a1b1fba5b34d98e466a8d6faa9dbf52 94875f15952db90fe0b6ba0a4b7833ca15446ae7fff42ab85078c9137477ce0c
2 tw87-h1-r2.physical-4.QiZSRhtL 6e67a85e02614e90b098cc9d674b03c872df8c170f7d281a159c78c1a4437cee 94274208aea55d2fa3b5117cbb6c79441b31027c1289f7dac42e8d4f0c0a561b 2cdff97d577a6ca52b88c9728a6e0befc722f74adf112e1233b158bf35ee4f18
3 tw87-h1-r3.physical-5.BHv1YqiO 70339b3ad5efa0f81bbc3e64deb2d9c74a297f0c2512bf9dbcf28275be1dfb5d 515bbe54cee5fe396558e25fde375eda523f788b64a01f60ae0df5dbf071bc91 08e8a3486cbf52ea3294b88ea25031f62315ec33f8af7523feb0008f07216cc4
ROWS
echo "S87 verified all 4 rejected ranks"
J="$D/tw88-pg.FRCqflpm"
O="$r/tw88-p1.oymulAfZ"
cd "$J"
sha256sum --quiet -c - <<CHECK
a3667ee8b18936f2cf5235db9bcae5a0d1540e7021565fdfa4937511cc23d9db  launch.sha256
a3ca1ff6dffde80e8f020c0e8fbdbc06e03d66883332f98d4ab6413abebe1ba5  audit.json
CHECK
sha256sum --quiet -c launch.sha256
for f in lane88.py lane88_owner.sh relay88.sh;do cmp "$f" "$F/$f";done
main_receipt "$O" 9888f00eb6ad5ea9420b3a2932601b1c31b210af2fb60d10399736a0d38ab144 0
grep -qx 2 relay88/exit
grep -qx 2 audit-exit
pin=73110240fde16f4f43f7ccf2883e9b4b628f8b082bfa354cdae2ae571566c954
bash lane88_owner.sh plan "$D" | cmp - plan.json
set +e
bash lane88_owner.sh audit "$D" "$pin" "$O/results" | cmp - audit.json
rc=("${PIPESTATUS[@]}")
set -e
[[ "${rc[*]}" == "2 0" ]]
python3 -B - "$O/results" <<'PY'
from hashlib import sha256
from pathlib import Path
from statistics import median
from math import isclose, isfinite
import json
import sys


def need(ok):
    if not ok:
        raise ValueError("S88 audit")


x=json.loads(Path("audit.json").read_bytes())
need(x["exact_chain_checks"]==2272 and x["passed_frames"]==0 and
     not x["model_claim"] and not x["service_eligibility"])
data=[]
resources=x["comm_resources"]
need(len(set(v["base"] for v in resources.values()))==1 and
     len(set(v["second"] for v in resources.values()))==1)
for rank in range(4):
    raw=(Path(sys.argv[1])/f"rank-{rank}.json").read_bytes()
    need(sha256(raw).hexdigest()==x["ranks_sha256"][rank])
    rr=json.loads(raw)
    need(rr["rank"]==rank and rr["physical"]==rank+2 and len(rr["frames"])==8)
    q=resources[str(rank)]
    need(q["base"]!=q["second"] and q["before"]-q["after"]==q["free_delta_bytes"]==74*1024**2)
    for k,item in enumerate(rr["frames"]):
        z=item["chain32"]["lane88"]
        n=1 if k<4 else 90
        need(z["resources"]==q and z["cycles"]==n and z["counts"]==[5*n,n])
    data.append(rr["frames"][4:])
for j,f in enumerate(x["frames"]):
    a=f["pairs"]["Z_vs_C"]
    need(a["sample_indices"]==list(range(2,14)))
    peak={arm:max(d[j]["samples"][i]["values"][arm]["peak"]
                  for d in data for i in range(2,14)) for arm in "CZ"}
    need(peak==a["regular_peak_bytes"] and peak["C"]-peak["Z"]==a["peak_bytes_saved"])
    ok=peak["C"]>=peak["Z"]
    for clock,key in (("wall","wall_ms"),("device","burst_ms")):
        values=[]
        for i in range(2,14):
            rows=[p[j]["samples"][i] for p in data]
            need(all("".join(row["order"])==("CZ" if i%2==0 else "ZC") for row in rows))
            c,z=[max(row["values"][arm][key] for row in rows)/6 for arm in "CZ"]
            need(isfinite(c) and isfinite(z) and min(c,z)>0)
            values.append(c-z)
        wins=sum(v>0 for v in values)
        groups=[median(values[p::2]) for p in (0,1)]
        ok=ok and wins>=7 and min(groups)>0 and median(values)>=0.261
        pair=a[clock]
        need(len(pair["paired_ms"])==12 and pair["wins"]==wins and
             all(isclose(v,w,abs_tol=1e-10) for v,w in zip(values,pair["paired_ms"])) and
             isclose(median(values),pair["paired_ms_saved"],abs_tol=1e-10) and
             all(isclose(pair["paired_ms_saved_by_order"][order],v,abs_tol=1e-10)
                 for order,v in zip(("CZ","ZC"),groups)))
    need(f["clear"]["Z"]==ok and not ok)
    print(f["rows"],"paired ms saved",*(round(a[k]["paired_ms_saved"],6) for k in ("wall","device")))
PY
echo "S88 matched all 4 rank receipts, 2,272 checks and the four timing rejections"

cd "$D/tw89-order.e8o1kCxW"
sha256sum --quiet -c - <<CHECK
6178d618bb51850b77b283b954d44e9bc5b513c87547e497293d8ff6052c5897  order89.py
a779489e6c1d492f10fa05fc5c2ed4ba1ed86991ff40a27287c47fa3f54fb584  issue59.py
ffab92fd9cf5d90f108ba137a56fc57469b30d528bd57b34c36d44a8f7966c54  report.json
CHECK
cmp issue59.py "$F/issue59.py"
cmp order89.py "$F/order89.py"
python3 -B order89.py "$D" |cmp - report.json
echo "S89 reproduced all 42 schedules and the S61 clock check"
