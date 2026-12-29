"""Append one reviewed observation to a NEW offline input and replan."""
import json
import sys
from copy import deepcopy
from pathlib import Path
from switch_planner import plan


def feedback(case, record):
    out = deepcopy(case)
    if record["scope"] != out["scope"] or not record["evidence"].strip():
        raise ValueError("unmatched scope or missing evidence")
    log = out.setdefault("observations", [])
    if any(r["evidence"] == record["evidence"] for r in log):
        raise ValueError("duplicate observation")
    gp = out["gp"]
    if record["candidate"] not in gp["candidates"]:
        raise ValueError("unknown candidate")
    gp["candidates"].remove(record["candidate"])
    if record["status"] in ("accepted", "rejected"):
        gp["x"].append(record["candidate"])
        gp["y"].append(record["margins"])
        if record.get("strategy_probe") is not None:
            out["transfer"]["probes"].append(record["strategy_probe"])
    elif record["status"] not in ("failed", "inconclusive"):
        raise ValueError("invalid outcome")
    log.append(record)
    return out


if __name__ == "__main__":
    def read(name):
        return json.loads(Path(name).read_text(encoding="utf-8-sig"))
    case = feedback(read(sys.argv[1]), read(sys.argv[2]))
    result = plan(case) if len(case["gp"]["candidates"]) >= 2 else {"status":"review pool"}
    with open(sys.argv[3], "x", encoding="utf-8") as target:
        target.write(json.dumps(case, allow_nan=False, indent=2))
    print(json.dumps(result, indent=2))
