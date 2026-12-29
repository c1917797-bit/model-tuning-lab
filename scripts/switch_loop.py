"""Controller for architecture review, measured canaries and scoped feedback."""
import argparse
import datetime
import json
from pathlib import Path

import check_skill_acceptance as routing
import skill_evolution
from switch_arch import build_architecture
from switch_planner import cover
from switch_trial import digest, require, script_id, replay

ROOT = Path(__file__).resolve().parents[1]
ROUTES = [
    ("verify cch910", "chicaihong01-host-maintenance"),
    ("核对推理环境指纹", "ascend-npu-environment-orientation"),
    ("model switch loop", "ascend-inference-tuning-loop"),
    ("model switch cover", "ascend-architecture-fit"),
    ("find Ascend implementation seam", "ascend-source-map"),
    ("model switch lookahead", "ascend-performance-optimization"),
    ("one-variable inference canary", "ascend-canary-implementation"),
    ("验收性能收益", "ascend-benchmark-evidence"),
    ("质量回归测试", "ascend-model-quality-evaluation"),
    ("model switch feedback", "mst-experience-ingestion"),
]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def route(case):
    entries = routing.catalog()
    actions = ROUTES.copy()
    if case["mode"] == "projection":
        actions.insert(6, ("昇腾算子优化", "ascend-operator-optimization"))
    skills = {}
    for phrase, owner in actions:
        selected = routing.select(entries, phrase, "scripts/switch_loop.py")
        require(selected == [owner], "ambiguous or missing route: " + owner)
        skills[owner] = skill_evolution.digest(ROOT / entries[owner]["path"] / "SKILL.md")
    rules = load(ROOT / skill_evolution.POLICY)["rules"]
    skill_evolution.audit(ROOT, rules, datetime.date.today())
    warnings = skill_evolution.match(rules, case["task"], "reuse")
    require(not any(w["blocked"] for w in warnings), "historical reuse blocked")
    return skills, [w["id"] for w in warnings]


def plan(case):
    skills, warnings = route(case)
    arc = build_architecture(case["source_path"], case["target_path"], case["catalog"])
    chosen = cover(**arc["graph"])
    result = dict(mode=case["mode"], case_sha256=digest(case), skills=skills, warnings=warnings,
                  changed=arc["changed"], excluded=arc["excluded"], cover=chosen,
                  deployment_permitted=False)
    for name in ("source", "target"):
        result[name] = dict(config_sha256=arc[name]["sha256"], index_sha256=case[name+"_index"])
    if case["mode"] == "projection":
        require("reuse-kv" in chosen["selected"]
                and "attention" in arc["graph"]["options"]["reuse-kv"][0]
                and case["catalog"]["options"]["reuse-kv"]["mode"] == "reuse",
                "selected implementation has no audited KV adapter")
        require(case["budget"] in (1, 2), "invalid budget")
        result.update(rows=[32, 16, 8, 4, 2, 1], budget=case["budget"],
                      scripts={p: script_id(p) for p in
                               ("switch_projection.py", "switch_trial.py", "switch_planner.py")})
    elif case["mode"] == "service":
        from switch_online import schedule
        result.update(schedule(case, chosen))
    else:
        raise ValueError("unrecognized mode")
    return result


def observe(case, frozen, receipt):
    require(digest(plan(case)) == digest(frozen), "stale plan or scope")
    if case["mode"] == "projection":
        result = replay(frozen, receipt)
        require(digest(result) == digest(receipt["decision"]), "inconsistent device replay")
        require(bool(result["feedback"]), "no target decision")
        return dict(**result, evidence=digest(receipt), plan_sha256=digest(frozen),
                    scope="projection only", next_action="review", skill="mst-experience-ingestion")
    from switch_online import update
    return update(case, frozen, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for command in ("plan", "observe", "service-run"):
        sub = subs.add_parser(command)
        sub.add_argument("case")
        if command != "plan":
            sub.add_argument("frozen")
        if command == "observe":
            sub.add_argument("receipt")
        sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    case = load(args.case)
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.action == "plan":
        report = plan(case)
    elif args.action == "observe":
        report = observe(case, load(args.frozen), load(args.receipt))
    else:
        from switch_service import service_run
        frozen = load(args.frozen)
        require(case["mode"] == "service" and digest(plan(case)) == digest(frozen),
                "service plan mismatch")
        report = service_run(case, frozen["schedule"], frozen["index"], digest(frozen))
    payload = json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(payload + "\n")
    print(digest(report))


if __name__ == "__main__":
    main()
