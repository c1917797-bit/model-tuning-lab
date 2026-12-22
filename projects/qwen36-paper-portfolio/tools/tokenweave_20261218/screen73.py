"""S73. Reject joint mixed-prefill paths with too little time left to remove.

Run on the original evidence host after recheck71.sh. No vLLM service or
driver operations. Uses the same D/tw19wd modules as the S71 clock audit.
"""
from pathlib import Path
import json
import sys

import cycle71_read as c
import joint70 as j
from residual73 import screen
from cycle71_read import need


STAGE = "tw71-cycles.6JbWRMQw"
OWNER = "tw71-c64.iDbdnObf"
RECOVERY = "tw71-read.ziXfSYq9"
PIN = "3d9cbf80e599053b246f8b9162a91e07105348dff9f2c4b026ed51f5d9cc5268"
MANIFEST = "a081d4295d64b7d4917b134659d674368a61bd06b9ba4db5ae1497af594dd6e9"


def run(d):
    stage = d/STAGE
    owner = d.parent/OWNER
    c.blob(stage/"launch.sha256", "52c0ef26448b1b2fc3dc08e0f1809765f25d063547f42ebb7dee67377b972723")
    c.blob(owner/"SHA256SUMS", MANIFEST)
    report = json.loads(c.blob(d/RECOVERY/"report.json", PIN), object_pairs_hook=c.unique)
    cycle = report["cycle"]
    need(c.blob(stage/"relay71/exit")==c.blob(stage/"Bobs.exit")==b"1\n" and
         report["diagnosis_exit"]==2 and report["formal"] is False and
         cycle["owner"]==report["owner"]==OWNER, "S71 sealed diagnosis")
    budget = c._budgets(d)
    need(budget == cycle["budget"], "wall revision")
    small, source = j.inputs(d,"Q32")
    full = c.rank_clocks(owner/"Bobs",report["observed"],c.Q64,
                         j.p.b.z.readers()[1],pins=cycle["rank_sha256"])
    large = full["samples"]
    for s in large:
        s["tasks"] = j.work(s["n"])
    need([c._summary(s) for s in large] == cycle["samples"] and
         full["rank_sha256"] == cycle["rank_sha256"],"S71 clock drift")
    out = {}
    for tier, samples in (("Q32",small),("Q64",large)):
        target = budget[tier]["target_ms_per_cycle"]
        out[tier] = screen(samples,target)
    return dict(tiers=out,budget=budget,source=dict(Q32=source["audit"],Q64=PIN),
                formal=False,numerical_gate_passed=False,throughput_claim=False,
                new_inference=False,upper_bounds_only=True)


if __name__=="__main__":
    need(len(sys.argv)==2,"evidence path")
    print(json.dumps(run(Path(sys.argv[1]).resolve(strict=True)),sort_keys=True,allow_nan=False))
