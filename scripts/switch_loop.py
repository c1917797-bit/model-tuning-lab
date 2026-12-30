"""Controller for architecture review, measured canaries and scoped feedback."""
import argparse
import datetime
import json
import math
import re
import hashlib
import subprocess
import sys
from pathlib import Path

from switch_arch import build_architecture
from switch_release import verify


def _inventory_command(argv):
    if argv[:2] != ["joint", "rewrite"]:
        return False
    args = argv[2:]
    if args[:1] == ["--dataset"]:
        args = args[2:]
    elif args and args[0].startswith("--dataset="):
        args = args[1:]
    return args[:1] == ["inspect"]


# Library users can release their scripts path immediately after import.
# Skip the normal controller dependencies only for the standalone inventory.
if __name__ != "__main__" or not _inventory_command(sys.argv[1:]):
    import check_skill_acceptance as routing
    import skill_evolution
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
    if case["mode"] in ("projection", "operator", "joint"):
        actions.insert(6, ("昇腾算子优化", "ascend-operator-optimization"))
    if case["mode"] == "joint":
        actions.extend([("HCCL communication analysis", "ascend-cannbot-profiler"),
                        ("runtime monkeypatch delivery", "runtime-monkeypatch-delivery")])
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


def operator_check(case, selected):
    """Run the existing maintainer's standalone scoring checks without reserving a device."""
    spec = case["operator"]
    implementation = spec["implementation"]
    require(implementation in selected, "operator is not in the selected cover")
    mode = case["catalog"]["options"][implementation]["mode"]
    files = {"campaign": Path(spec["campaign"])}
    if spec.get("report"):
        files["report"] = Path(spec["report"])
    if mode != "new":
        require(spec.get("profile"), "need measured kernel attribution before optimizing")
        files["profile"] = Path(spec["profile"])
    def fingerprint():
        return {key:hashlib.sha256(path.read_bytes()).hexdigest() for key,path in files.items()}
    hashes = fingerprint()
    require(hashes == spec["sha256"], "operator inputs changed")
    folder = ROOT/".agents"/"skills"/"ascend-operator-optimization"/"scripts"
    checker = folder/"check_score_inputs.py"
    args = [sys.executable, "-X", "utf8", "-B", str(checker), "--campaign",
            str(files["campaign"]), "--scoring-revision", spec["scoring_revision"]]
    if "report" in files:
        args += ["--report", str(files["report"])]
    run = subprocess.run(args, capture_output=True, encoding="utf-8", timeout=30)
    require(run.returncode in (0, 1, 2) and run.stdout.strip(), "unsupported CannBot inputs")
    data = json.loads(run.stdout)
    require(data["operator"] == spec["name"] and hashes == fingerprint(),
            "wrong operator or unstable inputs")
    state = {0:"review_build_and_oracle", 1:"baseline_measurement_required", 2:"blocked"}
    return dict(next_action=state[run.returncode], score_inputs=data, inputs=hashes,
                checker={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (checker, folder/"audit_confirmation.py")},
                device_requested=False, generation_started=False)


def plan(case):
    skills, warnings = route(case)
    arc = build_architecture(case["source_path"], case["target_path"], case["catalog"])
    chosen = cover(**arc["graph"])
    result = dict(mode=case["mode"], case_sha256=digest(case), skills=skills, warnings=warnings,
                  changed=arc["changed"], excluded=arc["excluded"], cover=chosen,
                  deployment_permitted=False)
    if case["mode"] == "operator":
        return dict(**result, operator=operator_check(case, chosen["selected"]))
    require(not any(case["catalog"]["options"][name]["mode"] == "new"
                    for name in chosen["selected"]), "new implementation needs independent validation")
    for name in ("source", "target"):
        require(re.fullmatch("[a-f0-9]{64}", case[name+"_index"]), "missing weight index")
        result[name] = dict(config_sha256=arc[name]["sha256"], index_sha256=case[name+"_index"])
        if name+"_shards_sha256" in case:
            pin = case[name+"_shards_sha256"]
            require(re.fullmatch("[a-f0-9]{64}", pin) and pin != "0"*64, "invalid shard pin")
            result[name]["shards_sha256"] = pin
    require(("shards_sha256" in result["source"]) == ("shards_sha256" in result["target"]),
            "pin both model payloads")
    if case["mode"] == "projection":
        require("reuse-kv" in chosen["selected"]
                and "attention" in arc["graph"]["options"]["reuse-kv"][0]
                and case["catalog"]["options"]["reuse-kv"]["mode"] == "reuse",
                "selected implementation has no audited KV adapter")
        require(case["budget"] in (1, 2), "invalid budget")
        result.update(knob="barriers", rows=[32, 16, 8, 4, 2, 1], budget=case["budget"],
                      scripts={p: script_id(p) for p in
                               ("switch_projection.py", "switch_trial.py", "switch_planner.py")})
    elif case["mode"] == "engine":
        from switch_engine import FILES
        require("reuse-kv" in chosen["selected"] and case["budget"] == 2
                and "attention" in arc["graph"]["options"]["reuse-kv"][0]
                and case["catalog"]["options"]["reuse-kv"]["mode"] == "reuse",
                "unknown engine binding")
        for side in ("source", "target"):
            require(re.fullmatch("[a-f0-9]{64}", case[side+"_tokenizer"]), "missing tokenizer")
            result[side]["tokenizer_sha256"] = case[side+"_tokenizer"]
        require(result["source"] != result["target"], "identical checkpoint metadata")
        result.update(scripts={p: script_id(p) for p in FILES})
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
        # BLAS on ARM and Windows can differ in the last bits of a solve.
        # Only relax regression coefficients; hashes, raw timings and choices stay exact.
        original = receipt["decision"]
        for expected, actual in zip(result["feedback"], original["feedback"]):
            if expected["migration"] is not None:
                for key in ("prior", "posterior", "sd", "net_lower"):
                    raw = actual["migration"][key]
                    require(type(raw) is float and math.isclose(expected["migration"][key], raw,
                            rel_tol=1e-12, abs_tol=1e-14), "regression drift")
                    expected["migration"][key] = raw
        require(digest(result) == digest(original), "inconsistent device replay")
        return dict(**result, evidence=digest(receipt), plan_sha256=digest(frozen),
                    scope="projection only", next_action="review", skill="mst-experience-ingestion")
    if case["mode"] == "engine":
        from switch_engine import validate, points
        from switch_planner import transfer
        src, dst = receipt["source"], receipt["target"]
        require(frozen["scripts"] == {p: script_id(p) for p in frozen["scripts"]},
                "engine implementation changed")
        arms = validate(frozen, dst, src)
        for report in (src, dst):
            expected = 3 if report is src else 2
            require(len(report["arms"]) <= expected and
                    (len(report["arms"]) == expected or report["arms"][-1]["accepted"] is False)
                    and type(report["complete"]) is bool, "truncated canary")
            require(set(report["versions"]) == {"torch", "torch_npu", "vllm", "vllm_ascend"},
                    "missing software identity")
            require(report["start_ns"] < report["end_ns"] and
                    math.isfinite(report["load_seconds"]) and report["load_seconds"] > 0
                    and all(pids and all(type(pid) is int and pid > 0 for pid in pids)
                            for pids in report["workers"].values()), "invalid worker or load record")
            base_sample = report["arms"][0]["warmup"][0]
            for entry in report["arms"]:
                require(type(entry["accepted"]) is bool and len(entry["warmup"]) == 2,
                        "missing paired warmup")
                if entry["accepted"]:
                    require(all(base_sample[k] == entry["warmup"][0][k]
                                for k in ("ids","prompt_ids","tokens")), "baseline drift")
                for sample in entry["warmup"] + [v for pair in entry["samples"] for v in pair.values()]:
                    require(all(re.fullmatch("[a-f0-9]{64}", sample[k])
                                for k in ("ids", "prompt_ids")) and
                            type(sample["tokens"]) is int and 8 <= sample["tokens"] <= 128 and
                            math.isfinite(sample["seconds"]) and sample["seconds"] > 0 and
                            type(sample["correct"]) is int and 0 <= sample["correct"] <= 8,
                            "invalid engine sample")
        feedback = []
        for arm in arms:
            row = dict(width=arm["width"], matched=arm["accepted"], gain=None, route="review")
            if arm["accepted"]:
                base = next(a for a in src["arms"] if a["width"] == arm["width"])
                gain, tail = points(arm)
                update = transfer([([1], points(base)[0])], [1], [gain], .1, 0)
                for key in ("prior", "posterior", "sd", "net_lower"):
                    require(math.isclose(update[key], arm["migration"][key],
                                         rel_tol=1e-12, abs_tol=1e-14), "calibration mismatch")
                if min(gain, tail) < 0 or not dst["complete"]:
                    update["route"] = "review"
                row.update(gain=gain, worst_time_margin=tail, calibration=update,
                           route=update["route"])
            feedback.append(row)
        return dict(scope="fixed eight requests, engine only", evidence=digest(receipt),
                    plan_sha256=digest(frozen), deployment_permitted=False,
                    complete=dst["complete"], feedback=feedback)
    from switch_online import update
    return update(case, frozen, receipt)


def main():
    if sys.argv[1:2] == ["cycle"]:
        from switch_cycle import main as cycle_main
        return cycle_main(sys.argv[2:])
    # Keep the first inventory available on a clean checkout before installing
    # optional numerical packages. All measurement routes still use joint.main.
    if _inventory_command(sys.argv[1:]):
        from switch_rewrite_dataset import DATA, inspect

        parser = argparse.ArgumentParser(prog="switch_loop.py joint rewrite")
        parser.add_argument("--dataset", type=Path, default=DATA)
        parser.add_argument("action", choices=["inspect"])
        options = parser.parse_args(sys.argv[3:])
        try:
            report = inspect(options.dataset)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2, allow_nan=False))
        return

    if sys.argv[1:2] == ["prefill-state"]:
        from switch_prefill_review import main as prefill_main
        return prefill_main(sys.argv[2:])
    if sys.argv[1:2] == ["gdn-controls"]:
        from switch_gdn_diagnose import main as controls_main
        return controls_main(sys.argv[2:])
    if sys.argv[1:2] == ["gdn-holdout"]:
        from switch_gdn_holdout import main as holdout_main
        return holdout_main(sys.argv[2:])
    if sys.argv[1:2] == ["gdn-screen"]:
        from switch_gdn_screen import main as gdn_main
        return gdn_main(sys.argv[2:])
    if sys.argv[1:2] == ["improve"]:
        from switch_followup import main as improve_main
        return improve_main(sys.argv[2:])
    if sys.argv[1:2] == ["upstream"]:
        from switch_upstream import main as upstream_main
        return upstream_main(sys.argv[2:])
    if sys.argv[1:2] == ["joint"]:
        from switch_joint import main as joint_main
        return joint_main(sys.argv[2:])
    if sys.argv[1:2] == ["p0"]:
        from switch_p0 import main as p0_main
        return p0_main(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for command in ("plan", "observe", "service-run"):
        sub = subs.add_parser(command)
        sub.add_argument("case")
        if command != "plan":
            sub.add_argument("frozen")
        if command == "observe":
            sub.add_argument("receipt")
            sub.add_argument("--source")
        sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    case = load(args.case)
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.action == "plan":
        report = plan(case)
    elif case["mode"] == "operator":
        raise ValueError("operator preparation is CPU only")
    elif args.action == "observe":
        value = load(args.receipt)
        if case["mode"] in ("projection", "engine"):
            paths = [args.receipt]
            if case["mode"] == "engine":
                require(args.source is not None, "provide --source SOURCE.json")
                paths.insert(0, args.source)
                value = dict(source=load(args.source), target=value)
            for path in paths:
                proof = Path(path).with_suffix("").with_name(Path(path).stem+"-proof.json")
                verify(load(proof), path, [2,3,4,5] if case["mode"] == "engine"
                       else [value["source"]["environment"]["physical"]])
        report = observe(case, load(args.frozen), value)
        if case["mode"] in ("projection", "engine"):
            report["native_receipts"] = [hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                         for p in paths]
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
