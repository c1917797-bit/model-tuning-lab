"""Replay a small decision and a routing example per skill. Read-only, no NPU."""
from __future__ import annotations

import argparse
from collections import Counter
import fnmatch
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import unicodedata

import check_skill_registry as registry

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ".agents/skills.registry.yaml"
CASES = ".agents/evals/skill-acceptance.yaml"
HISTORY = "ac44722b6d4c18af564728981eaed7629948dcea"
PREFIX = ".agents/workstreams/hypic-npu03-cpu-binding-fix-20261007/skill-cases/"
OPERATOR = "ascend-operator-optimization"
EXPERIMENT = ".agents/experiments/exp-20261217-add-example-310p3.yaml"


def read_yaml(name):
    return registry.mapping((ROOT / name).read_text(encoding="utf-8"), name)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def matches(path, scope):
    """Match repository-relative path components. Only ** crosses directories."""
    if not scope:
        return not path
    if scope[0] == "**":
        return matches(path, scope[1:]) or bool(path and matches(path[1:], scope))
    return bool(path and fnmatch.fnmatchcase(path[0], scope[0]) and matches(path[1:], scope[1:]))


def select(entries, request, path):
    """Literal discovery check only. Retain ambiguity across independent actions."""
    request = normalize(request)
    parts = path.replace("\\", "/").split("/")
    if any(p in ("", ".", "..") or ":" in p for p in parts):
        raise ValueError(f"expected a repository-relative path: {path}")
    hits = []
    for name, entry in entries.items():
        if entry["status"] == "deprecated":
            continue
        for trigger in map(normalize, entry["triggers"]):
            pattern = re.escape(trigger)
            if trigger[0].isascii() and trigger[0].isalnum():
                pattern = r"(?<![a-z0-9_])" + pattern
            if trigger[-1].isascii() and trigger[-1].isalnum():
                pattern += r"(?![a-z0-9_])"
            for hit in re.finditer(pattern, request):
                hits.append((name, hit.start(), hit.end()))
    # A specific phrase absorbs its generic parent only at the same occurrence.
    return sorted({
        name for name, start, end in hits
        if not any(l <= start and end <= r and (l, r) != (start, end) for _, l, r in hits)
        and any(matches(parts, scope.split("/")) for scope in entries[name]["scope"])
    })


def catalog():
    registry.validate(ROOT)
    entries = {s["id"]: s for s in read_yaml(REGISTRY)["skills"]}
    seen = {}
    for name, entry in entries.items():
        for trigger in map(normalize, entry["triggers"]):
            if trigger in seen:
                raise ValueError(f"duplicate trigger {trigger!r}: {seen[trigger]} and {name}")
            seen[trigger] = name
    return entries


def batch(specs):
    """Read pinned blobs in one Git process. Never execute archived source."""
    specs = list(dict.fromkeys(specs))
    if any("\n" in spec or "\r" in spec for spec in specs):
        raise ValueError("invalid Git object expression")
    stream = io.BytesIO(subprocess.check_output(
        ["git", "--no-replace-objects", "cat-file", "--batch"], cwd=ROOT,
        input=("\n".join(specs) + "\n").encode(),
    ))
    results = {}
    for spec in specs:
        header = stream.readline().decode().split()
        if len(header) != 3 or header[1] != "blob":
            raise ValueError(f"missing blob {spec}, use a full clone with archive history")
        size = int(header[2])
        blob = stream.read(size)
        if len(blob) != size or stream.read(1) != b"\n":
            raise ValueError(f"truncated blob {spec}")
        results[spec] = header[0], blob
    return results


def verify_case(name, case, blobs):
    if case["skill"] != name or not case["evidence"]:
        raise ValueError(f"{name}: wrong case identity or no evidence")
    commit = case["tested_main_commit"]
    for path, key in ((REGISTRY, "tested_registry_git_blob_oid"),
                      (f".agents/skills/{name}/SKILL.md", "tested_skill_git_blob_oid")):
        if blobs[f"{commit}:{path}"][0] != case[key]:
            raise ValueError(f"{name}: historical version mismatch for {path}")
    for record in case["evidence"]:
        path = record["path"]
        if hashlib.sha256(blobs[f"{HISTORY}:{path}"][1]).hexdigest() != record["sha256"]:
            raise ValueError(f"{name}: evidence digest mismatch for {path}")


def observations(entries):
    specs = {name: f"{HISTORY}:{PREFIX}{name}.json" for name in entries if name != OPERATOR}
    files = batch(specs.values())
    history = {name: json.loads(files[spec][1]) for name, spec in specs.items()}
    needed = []
    for name, case in history.items():
        commit = case["tested_main_commit"]
        needed.extend([f"{commit}:{REGISTRY}", f"{commit}:.agents/skills/{name}/SKILL.md"])
        needed.extend(f"{HISTORY}:{row['path']}" for row in case["evidence"])
    blobs = batch(needed)
    for name, case in history.items():
        verify_case(name, case, blobs)
    facts = {name: case["observed"] for name, case in history.items()}
    exp = read_yaml(EXPERIMENT)
    if exp["id"] != Path(EXPERIMENT).stem or exp["environment"]["soc"] != "Ascend310P3":
        raise ValueError("unexpected operator case identity")
    facts[OPERATOR] = dict(exp["evidence"], cases=exp["protocol"]["cases"])
    return facts, history


# These are scoped probes of recorded observations, never release predicates.
# Thresholds (e.g. 47 columns) belong exclusively to the archived contract.
GATES = {
    "chicaihong01-host-maintenance": lambda r: (
        r["real_foreign_npu_process_detected"] and r["scored_requests_before_abort"] == 0
        and r["exact_owned_service_released"] and r["foreign_container_preserved"]
    ),
    "ascend-benchmark-evidence": lambda r: (
        r["old_control_gpu_memory_utilization"] == r["r9_common_gpu_memory_utilization"]
    ),
    "ascend-model-quality-evaluation": lambda r: (
        r["request_boundary_events_joinable"] and r["existing_worker_and_repair_events_have_request_ids"]
    ),
    "ascend-cannbot-profiler": lambda r: (
        r["prefill_four_rank_level1_pipe_metrics_present"] and r["prefill_kernel_detail_columns_each_rank"] >= 47
    ),
    "ascend-operator-optimization": lambda r: (
        r["trace_count"] == r["valid_reports"] > 0
        and r["passed_case_checks"] == r["valid_reports"] * len(r["cases"])
    ),
    "ascend-inference-tuning-loop": lambda r: (
        r["hypic_phase6_retry5_terminal_environmental_failure"] and r["hypic_phase6_retry5_scored_requests"] == 0
    ),
    "ascend-npu-environment-orientation": lambda r: (
        r["image_digest_pinned"] and r["source_commit_pinned"] and r["model_index_and_dataset_hashes_pinned"]
    ),
    "paper-ingestion": lambda r: (
        r["paper_source_rechecked"] and r["exact_author_git_commit_pinned"]
    ),
    "ascend-architecture-fit": lambda r: (
        r["target_linear_layers"] + r["target_full_layers"] == r["target_text_layers"]
    ),
    "ascend-source-map": lambda r: (
        r["r13_actual_container_bind_list_retained"] and r["r13_in_container_python_digest_verified"]
    ),
    "ascend-canary-implementation": lambda r: (
        r["same_sample_and_explicit_boundaries"] and r["enabled_prediction"] == r["disabled_prediction"] == r["reference"]
    ),
    "ascend-performance-optimization": lambda r: (
        r["profiled_probe_control_tpot_ms"] > 0 and math.isclose(
            100 * (1 - r["profiled_probe_candidate_tpot_ms"] / r["profiled_probe_control_tpot_ms"]),
            r["profiled_probe_tpot_reduction_percent"], abs_tol=1e-6,
        )
    ),
    "runtime-monkeypatch-delivery": lambda r: (
        r["r12_scored_responses"] == r["r12_four_worker_hot_proofs"] > 0
    ),
    "paper-to-ascend-reproduction": lambda r: (
        r["historical_same_lane_performance_units_valid"] == 2 * 3
    ),
    "paper-to-ascend-reporting": lambda r: (
        0 <= r["r12_four_worker_hot_responses"] < r["r12_scored_responses"]
    ),
    "paper-to-ascend": lambda r: (
        r["r12_clean_foreign_process_guard_samples"] > 0
        and r["r12_explicit_scored_responses"] == r["r12_four_worker_hot_proofs"] > 0
    ),
    "mst-agentsmd-authoring": lambda r: (
        r["maintainer_role"] and r["registry_pointer"] and r["skill_tree_pointer"] and not r["duplicated_workflows"]
    ),
    "mst-experience-ingestion": lambda r: (
        r["attempts_checked"] >= 2 and r["immutable_raw_hashes_checked"] and r["structured_eval_added"]
    ),
    "mst-git-checkpoint-policy": lambda r: (
        r["confirmed_policy"] == "commit_implies_push"
        and r["validation_exit_code"] == r["commit_push_exit_code"] == 0 and r["worktree_clean_after_push"]
    ),
    "mst-loop-engineering-framework": lambda r: (
        r["goal_horizons"] == 3 and bool(re.fullmatch(r"exec-[0-9a-f]+", r["active_operation"]))
    ),
    "mst-maintainer-handoff": lambda r: (
        r["required_ordered_sections"] == 9 and r["global_handoff_untouched"]
    ),
    "mst-parallel-workstreams": lambda r: (
        r["local_ahead"] > 0 and r["remote_ahead"] == 0 and r["repaired_integration_state"] == "not-ready"
    ),
    "mst-practice-iteration-planning": lambda r: (
        r["first_validator_exit"] != 0 and r["repaired_validator_exit"] == 0 and r["future_iterations_with_pass_criteria"] > 0
    ),
    "mst-repo-onboarding": lambda r: (
        r["registry_skill_ids"] == r["skill_directories"] == r["skill_entrypoints"] > 0
    ),
    "mst-repo-transformation": lambda r: (
        r["product_entrypoint_preserved"] and r["runtime_skill_separated"] and r["fixture_validator_exit_code"] == 0
    ),
    "mst-runtime-skill-boundary": lambda r: (
        r["visibility"] == "tenant" and r["maintainer_path_absent"]
        and r["publish_default"] == "deny" and r["safety_review"] == "required"
    ),
    "mst-skill-governor": lambda r: (
        r["reusable_problem_recorded"] and r["registry_reason_recorded"] and r["replayable_verification_added"]
    ),
    "mst-skill-tree-design": lambda r: (
        r["default_core_skills"] + r["justified_additional_skills"] == r["total_skills"] == r["unique_ids"]
    ),
    "mst-tool-adapter-boundary": lambda r: (
        r["claude_is_exact_one_line_agents_shim"] and not r["duplicate_governance_rules"]
    ),
    "mst-transformation-verification": lambda r: (
        r["branch_validator_exit_code"] == 0 and r["registered_skills"] == r["unique_ids"] > 0
        and r["missing_or_orphan_skills"] == r["missing_frontmatter"] == 0
    ),
}


def replay(entries, cases, facts):
    for label, source in [("cases", cases), ("observations", facts), ("gates", GATES)]:
        diff = set(entries) ^ set(source)
        if diff:
            raise ValueError(f"{label} do not match registry: {sorted(diff)}")
    for name, case in cases.items():
        hits = select(entries, case["request"], case["path"])
        if hits != [name]:
            raise ValueError(f"{name}: unexpected routing {hits}")
        change = case["change"]
        if not case["gate"] or len(change) != 1 or type(case["expected"]) is not bool:
            raise ValueError(f"{name}: missing gate or invalid counterexample")
        field, value = next(iter(change.items()))
        current = facts[name]
        if field not in current or current[field] == value or isinstance(value, bool) != isinstance(current[field], bool):
            raise ValueError(f"{name}: ineffective change for {field}")
        check = GATES[name]
        expected = case["expected"]
        result = check(current)
        flipped = check(current | change)
        if result is not expected or type(flipped) is not bool or flipped == expected:
            raise ValueError(f"{name}: decision or counterexample failed: {case['gate']}")


def audit(entries):
    config = read_yaml(CASES)
    if config["schema"] != "skill-acceptance/v1":
        raise ValueError("unknown case schema")
    cases = config["cases"]
    facts, history = observations(entries)
    replay(entries, cases, facts)
    rows = []
    for name, case in cases.items():
        archived = history.get(name)
        same = None
        if archived:
            # Treat a Windows CRLF checkout as the same document.
            text = (ROOT / entries[name]["path"] / "SKILL.md").read_text(encoding="utf-8").encode()
            oid = hashlib.sha1(f"blob {len(text)}\0".encode() + text).hexdigest()
            same = oid == archived["tested_skill_git_blob_oid"]
        rows.append(dict(skill=name, fact=case["gate"], expected=case["expected"],
                         historical_status=archived["long_term_acceptance"] if archived else "operator-record",
                         same_skill_text=same, evidence_links=len(archived["evidence"]) if archived else 0))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--list", action="store_true", help="show historical labels and each bounded fact")
    group.add_argument("--json", action="store_true", help="print all rows after successful replay")
    group.add_argument("--route", metavar="REQUEST", help="look up literal triggers only")
    parser.add_argument("--path", help="repository-relative target for --route")
    args = parser.parse_args()
    entries = catalog()
    if args.route is not None:
        if not args.path:
            parser.error("--route requires --path")
        hits = select(entries, args.route, args.path)
        print(", ".join(hits) or "No literal match")
        return 0 if len(hits) == 1 else 2
    if args.path:
        parser.error("--path requires --route")
    rows = audit(entries)
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    if args.list:
        for row in rows:
            print("{skill} | history={historical_status} | same_text={same_skill_text} | "
                  "{fact} = {expected}".format(**row))
    print(f"PASS: {len(rows)} routes + {len(rows)} decisions + {len(rows)} counterexamples")
    print("Historical labels:", dict(Counter(r["historical_status"] for r in rows)))
    print("Verified archive evidence links:", sum(r["evidence_links"] for r in rows))
    print("Skill documents changed since recorded test:", sum(r["same_skill_text"] is False for r in rows))
    print("Offline only. No new device, release or end-to-end certification.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        sys.exit(f"FAIL: {error}")
