"""Discover scoped metric rules from retained evidence, or replay a local report."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import tempfile

import replay_skill_workflows as history
import verify_device_evidence as device
from pg.metric_learning import (VERSION, analyze, check_transition, label, learn, report)
from pg.observations import digest
from pg.procedural_graph import ROOT, load, require
from pg.synthesis import decide, observation

GRAPH = ROOT / ".agents/metric-graph.json"
INBOX = ROOT / ".agents/observations"
TYPES = {".txt", ".log", ".md"}


def table(run, text, prefix):
    # A report can include other workloads and counterfactuals in adjacent sections.
    lines = text.splitlines()
    start, = [i for i, line in enumerate(lines) if line.startswith(prefix)]
    end = next((i for i in range(start, len(lines)) if not lines[i].startswith("|")), len(lines))
    section = "\n"*start + "\n".join(lines[start:end])
    return replace(report("hypic", run, section), sha=digest(text))


def historical():
    """Cross-check free-text extraction against existing audited statistics."""
    data = history.load()
    replay = history.replay(data)
    scores = replay["ascend-model-quality-evaluation"]
    canary = replay["ascend-canary-implementation"]
    receipt = json.loads(device.RECORD.read_bytes())
    device.verify(receipt)
    path = history.archive.HISTORY + ":" + history.WORK + "FINAL_EVIDENCE_DECISION.md"
    earlier = history.archive.batch([path])[path][1].decode()
    docs = [
        report("hypic", "oct07", earlier),
        table("oct13", data["perf"], "| Metric | G1 mean"),
        table("r19", data["quality"], "| 数据集 | G1正确/总数"),
        report("hypic", "canary", data["on"]),
        table("dev5", (ROOT / "docs/DEVICE_EVIDENCE.md").read_text("utf8"), "| GSM8K 场景 |"),
    ]
    require(not any(doc.issues for doc in docs), "incomplete historical extraction")
    old, current, quality, enabled, december = [{p.name: p for p in d.pairs} for d in docs]
    for name, pair in {"tpot": [.0775641, .0602237], "ttft p95": [80.77549, 43.20990],
                       "throughput": [117.293, 166.8247]}.items():
        measured = replay["ascend-benchmark-evidence"]["metrics"][name.replace(" ", "_")]
        for row, expected, scale in ((old[name], pair, 1),
                                     (current[name], measured["medians"], 1000 if name == "tpot" else 1)):
            require(label(row) == "improved" and all(
                math.isclose(x*scale, y) for x, y in zip([row.before, row.after], expected)),
                "performance disagreement")
    for dataset in ("longbench", "gsm8k"):
        check_counts(quality[dataset + " accuracy"], scores[dataset], scores[dataset]["responses_per_arm"])
    for name, mode in (("普通 c1", "c1"), ("普通 c16", "full"), ("显式热路径", "hot")):
        check_counts(december[name + " accuracy"], receipt["quality"][mode], 1319)
    require(canary["enabled"] != canary["reference"] and not canary["scale"]
            and label(enabled["longbench semantic"]) == "regressed", "canary disagreement")
    require(scores["longbench"]["recorded_verdict"] == "REJECT_OR_QUALIFY", "quality drift")
    return docs


def check_counts(p, record, total):
    require(p.count == total and [round(p.before*total), round(p.after*total)] == record["correct"],
            "quality count disagreement")


def read_report(path, scope):
    require(not path.is_symlink() and path.is_file() and path.stat().st_size <= 1_048_576,
            "need a regular report up to 1 MiB")
    return report(scope, path.stem, path.read_text("utf-8-sig"))


def incoming(root):
    require(not root.is_symlink(), "linked inbox")
    if not root.exists():
        return []
    docs = []
    for folder in sorted(root.iterdir()):
        require(folder.is_dir() and not folder.is_symlink(),
                "expected a domain folder")
        for path in sorted(folder.iterdir()):
            require(path.suffix in TYPES and len(docs) < 120, "unexpected report or budget reached")
            docs.append(read_report(path, folder.name))
    return docs


def replay_doc(doc, graph, paper):
    result = analyze(doc, graph)
    for p, item in zip(doc.pairs, result["observations"]):
        if p.count and not doc.issues:
            row = observation(p.name, doc.sha, "validation", round(p.before*p.count),
                              round(p.after*p.count), p.count)
            item["paper_route"] = decide(paper, row)
            require(item["paper_route"] == row["goal"], "existing quality-route regression")
    return result


def evolve(docs, previous):
    graph, pending = learn(docs)
    check_transition(previous, graph)
    paper = load()
    results = [replay_doc(doc, graph, paper) for doc in docs]
    for doc, result in zip(docs, results):
        prior = analyze(doc, previous)
        if prior["action"] in ("risk", "stop_scale"):
            require(result["action"] == prior["action"], "lost negative signal")
    return graph, dict(changed=graph != previous, rules=len(graph["rules"]),
                       pending=pending, reports=results, deployment_approved=False)


def encode(graph):
    return json.dumps(graph, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def install(path, old, graph):
    """Replace only the data graph. Recheck the on-disk base before rename."""
    check_transition(old, graph)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf8",
                                     newline="\n", delete=False) as handle:
        temp = Path(handle.name)
        handle.write(encode(graph))
    try:
        require(not path.is_symlink() and (json.loads(path.read_bytes()) if path.exists()
                else dict(schema=VERSION, rules={})) == old, "base changed")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="require exact reproducibility")
    mode.add_argument("--update", action="store_true", help="write only the verified metric graph")
    mode.add_argument("--input", type=Path, help="preview a file or a directory of local reports")
    parser.add_argument("--scope", help="domain and workload id for local preview")
    args = parser.parse_args()
    require(bool(args.input) == bool(args.scope), "use --input and --scope together")
    require(not GRAPH.is_symlink(), "linked graph")
    previous = json.loads(GRAPH.read_bytes()) if GRAPH.exists() else dict(schema=VERSION, rules={})
    if args.input:
        require(not args.input.is_symlink(), "linked path")
        paths = sorted(args.input.iterdir()) if args.input.is_dir() else [args.input]
        require(0 < len(paths) <= 120, "invalid local batch size")
        local = [read_report(path, args.scope) for path in paths]
        # Never fit on the file being predicted. Local proposals are ephemeral.
        results = [replay_doc(doc, previous, load()) for doc in local]
        preview, pending = learn(local)
        output = dict(reports=results, preview=preview, pending=pending, deployment_approved=False)
    else:
        graph, output = evolve(historical() + incoming(INBOX), previous)
        actions = [r["action"] for r in output["reports"][:5]]
        require(actions[0] == "review_gain" and actions[1] in ("review_gain", "reconcile")
                and actions[2:] == ["risk", "stop_scale", "risk"], "control route drift")
        if args.check:
            require(GRAPH.is_file() and GRAPH.read_text("utf8") == encode(graph), "graph out of date")
        if args.update and output["changed"]:
            install(GRAPH, previous, graph)
    print(json.dumps(output, ensure_ascii=False, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
