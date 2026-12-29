"""Replay a fixed same-model pair. Never use rebuild outcomes for the prior."""
import json
from pathlib import Path
import yaml
from switch_planner import transfer


def replay():
    root = Path(__file__).resolve().parents[1]/".agents"/"experiments"
    def load(tag):
        file = root / ("exp-20261221-qwen38-" + tag + ".yaml")
        return yaml.safe_load(file.read_text(encoding="utf-8"))
    original, rebuilt = load("stable30"), load("rebuild")
    old = original["results"]["steady"]
    new = rebuilt["results"]["steady"]
    rows = {}
    for key in ("b4s", "b4b", "b8s", "b8b"):
        a = old[key]["gain_pct"]/100
        b = new["workloads"][key]["gain_pct"]/100
        estimate = transfer([([1], a)], [1], [b], .05, 0)
        rows[key] = dict(original_pct=a*100, rebuilt_pct=b*100,
                         prior_error_pp=100*(estimate["prior"]-b),
                         updated_pct=100*estimate["posterior"])
    return dict(scope="same-model retrospective only", rows=rows,
                rejected_or_failed=old.get("boundary", original["results"]["boundary"]),
                deployment_permitted=False)


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
