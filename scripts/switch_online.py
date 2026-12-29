"""Convert verified switch_service pairs into the next request canary plan."""
from copy import deepcopy
import math

from switch_planner import search, transfer
from switch_service import service_schedule, service_result
from switch_trial import digest, require


def schedule(case, chosen):
    cfg = service_schedule(case)
    require(sorted(case["service"]["active_implementations"]) == sorted(chosen["selected"]),
            "service does not implement the selected cover")
    require(case.get("hold") is not True, "failed canary requires review")
    history = case.get("history", [])
    scope = digest([case["target_index"], case["catalog"]["target_sha256"],
                    {k: v for k, v in cfg.items() if k not in ("features", "candidates")}])
    x, y = [], []
    for row in history:
        require(row["scope_id"] == scope and len(row["margins"]) == 4 and
                all(math.isfinite(v) for v in row["margins"]), "incompatible history")
        x.append(row["feature"])
        y.append(row["margins"])
    if len(cfg["features"]) > 1 and len(x) >= 2:
        ranking = search(x, y, cfg["features"])
        index = ranking[0]["index"]
    else:
        ranking, index = [], 0  # actual cold-start pairs, never invented labels
    return dict(schedule=cfg, index=index, ranking=ranking, scope_id=scope)


def update(case, frozen, receipt):
    cfg, index = frozen["schedule"], frozen["index"]
    evidence = service_result(case, cfg, index, digest(frozen), receipt)
    out = deepcopy(case)
    rows = out.setdefault("observations", [])
    require(all(r["evidence"] != evidence["evidence"] for r in rows), "duplicate receipt")
    knob = out["service"]["candidates"].pop(index)
    rows.append(dict(**evidence, knob=knob, plan_sha256=digest(frozen)))
    if evidence["margins"] is not None:
        history = out.setdefault("history", [])
        history.append(dict(scope_id=frozen["scope_id"], feature=cfg["features"][index],
                            margins=evidence["margins"], evidence=evidence["evidence"]))
        previous = [([1, *r["feature"]], r["margins"][2]+cfg["limits"]["min_gain"])
                    for r in history[:-1]]
        migration = transfer(previous, [1, *cfg["features"][index]], [evidence["gain"]], .1, 0)
        if evidence["status"] != "accepted":
            migration["route"] = "review"
        rows[-1]["calibration"] = migration
    out["hold"] = evidence["margins"] is None or not out["service"]["candidates"]
    out["deployment_permitted"] = False
    return out
