"""Paired identical-instrument Q32 comparison, always diagnostic.

Use the private service observations to compare the two arms directly as
well as to both sealed native controls. Never writes an attestation of losslessness.
"""
import json
from pathlib import Path
import sys

import span32 as span
import split29 as base
from split29 import check, digest


def audit(d):
    here = Path(__file__).resolve().parent
    check(here == d/"tw19wd" and digest(Path(span.__file__)) ==
          "7f496af39c41b085245151db945e94fa4231622b388bb97672d9556858465330" and
          digest(Path(base.__file__)) ==
          "b8d3e924e70ec40a9e343e942a86f32e691f1ccba36b1900d660452afdd4e9f2",
          "sources or location")
    reports, arms, traces, pins = [], [], [], {}
    for side in ("A", "C"):
        stage = "tw29-span"+side.lower()+"32"
        owners = list(d.parent.glob(stage+".*"))
        check(len(owners) == 1, "unique owner")
        owner = owners[0]
        job = base.prepare(d/"pressure02", side, span)
        report = base.audit(job, owner)
        file = here/(stage+"-audit.json")
        check(report["owner"] == owner.name and
              json.dumps(report, sort_keys=True, allow_nan=False)+"\n" == file.read_text(),
              "reopen exact audit")
        pins[stage] = digest(file)
        arm, rows, _ = base.read_current(job, owner)
        reports.append(report)
        arms.append(arm)
        traces.append(rows)
    pair = span.compare(*reports)
    current = base.compare(*arms, *traces)
    check(current["gates"]["full_layout"] and current["http"]["measured_exact"] == 32,
          "only compare device time for identical layout and output IDs")
    return dict(pins=pins, timing=pair, direct=current, formal=False, free=False,
                eligible=reports[0]["extra"]["probe"]["num_eligible"],
                target="request-20", accuracy=False, numerical_admission=False)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]).resolve(strict=True)), sort_keys=True, allow_nan=False))
