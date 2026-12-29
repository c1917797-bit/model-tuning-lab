"""Convert verified switch_service pairs into the next request canary plan."""
from copy import deepcopy
import math

from switch_planner import search, transfer
from switch_service import check_sha, service_schedule, service_result
from switch_trial import digest, require


def _checked_history(case, cfg, scope):
    """Keep the training cache in one-to-one correspondence with measured observations."""
    history = case.get("history", [])
    observations = case.get("observations", [])
    require(isinstance(history, list) and isinstance(observations, list),
            "invalid service history")
    seen, measured = set(), []
    for obs in observations:
        require(isinstance(obs, dict), "invalid observation")
        check_sha(obs.get("evidence"))
        check_sha(obs.get("plan_sha256"))
        require(obs["evidence"] not in seen, "duplicate receipt")
        seen.add(obs["evidence"])
        require(obs.get("scope_id") == scope, "incompatible history")
        if obs.get("margins") is None:
            require(obs.get("status") in ("failed", "inconclusive", "rejected"),
                    "missing measured margins")
            continue
        measured.append(obs)
    require(len(measured) == len(history), "missing or duplicated history source")
    for row, obs in zip(history, measured):
        require(isinstance(row, dict) and row.get("scope_id") == scope and
                row.get("evidence") == obs["evidence"], "incompatible history")
        margins = obs["margins"]
        require(isinstance(margins, list) and len(margins) == 4 and
                all(type(v) in (float, int) and math.isfinite(v) for v in margins) and
                digest(row.get("margins")) == digest(margins), "inconsistent margins")
        require(obs.get("status") == ("accepted" if min(margins) >= 0 else "rejected") and
                type(obs.get("gain")) in (float, int) and
                math.isclose(obs["gain"] - cfg["limits"]["min_gain"], margins[2],
                             abs_tol=1e-14), "inconsistent decision")
        # Reuse the runner's valid knob domain and feature encoding.
        prior = service_schedule({"service": dict(case["service"], candidates=[obs.get("knob")])})
        require(digest(row.get("feature")) == digest(prior["features"][0]),
                "inconsistent measured feature")
    return history


def schedule(case, chosen):
    cfg = service_schedule(case)
    require(sorted(case["service"]["active_implementations"]) == sorted(chosen["selected"]),
            "service does not implement the selected cover")
    require(case.get("hold") is not True, "failed canary requires review")
    scope = digest([case["target_index"], case["catalog"]["target_sha256"],
                    {k: v for k, v in cfg.items() if k not in ("features", "candidates")}])
    x, y = [], []
    for row in _checked_history(case, cfg, scope):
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
    _checked_history(case, cfg, frozen["scope_id"])
    evidence = service_result(case, cfg, index, digest(frozen), receipt)
    out = deepcopy(case)
    rows = out.setdefault("observations", [])
    require(all(r["evidence"] != evidence["evidence"] for r in rows), "duplicate receipt")
    knob = out["service"]["candidates"].pop(index)
    rows.append(dict(**evidence, knob=knob, plan_sha256=digest(frozen),
                     scope_id=frozen["scope_id"]))
    if evidence["margins"] is not None:
        history = out.setdefault("history", [])
        history.append(dict(scope_id=frozen["scope_id"], feature=list(cfg["features"][index]),
                            margins=list(evidence["margins"]), evidence=evidence["evidence"]))
        previous = [([1, *r["feature"]], r["margins"][2]+cfg["limits"]["min_gain"])
                    for r in history[:-1]]
        migration = transfer(previous, [1, *cfg["features"][index]], [evidence["gain"]], .1, 0)
        if evidence["status"] != "accepted":
            migration["route"] = "review"
        rows[-1]["calibration"] = migration
    out["hold"] = evidence["margins"] is None or not out["service"]["candidates"]
    out["deployment_permitted"] = False
    return out
