"""Route a reviewed model transition before profiling or generating any code."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

from switch_arch import _digest, build_architecture
import switch_adaptation
import switch_auxiliary
import switch_checkpoint
from switch_joint_contract import uses_auxiliary
from switch_memory import require_service_data
import switch_onboarding
from switch_space import estimate
from switch_planner import cover
from switch_trial import digest, require


def _identity(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) and x != "0" * 64


def _positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def _baseline(case, record, result):
    """Goals come from the frozen case, never from the measurement."""
    require_service_data(case, record)
    require(
        record["schema"] == "switch-baseline/v2"
        and record["case_sha256"] == digest(case)
        and record.get("admission_sha256") == result["admission_sha256"]
        and record["scope"] == "service"
        and record["reviewed"] is True
        and record["comparable"] is True
        and all(record.get(k, False) is False for k in ("synthetic", "fixture", "demo")),
        "unreviewed or incomparable baseline",
    )
    loads, goals, cells = case["workloads"], case["baseline_goals"], record["cells"]
    require(
        all(isinstance(x, list) for x in (loads, goals, cells))
        and len(loads) == len(goals) == len(cells) > 0,
        "missing baseline workload",
    )
    proofs = [record["review_sha256"], record["runtime_sha256"]]
    if "integration" in result:
        integration = result["integration"]
        require(
            integration["scope"] == "service"
            and record["runtime_sha256"] == integration["runtime_sha256"],
            "offline or different integration runtime",
        )
        proofs.extend([integration["result_sha256"], integration["review_sha256"]])
    required = (
        ("ttft_ms", "max_ttft_ms"),
        ("tpot_ms", "max_tpot_ms"),
        ("throughput_tps", "min_throughput_tps"),
    )
    failures, quality, seen = [], [], set()
    for w, goal, cell in zip(loads, goals, cells):
        key = digest(w)
        require(
            key == goal["workload_sha256"] == cell["workload_sha256"] and key not in seen,
            "changed or duplicate workload",
        )
        seen.add(key)
        proofs.append(cell["evidence_sha256"])
        require(type(cell["quality_pass"]) is bool, "missing quality gate")
        if not cell["quality_pass"]:
            quality.append(key)
        for metric, bound in required:
            value, limit = cell[metric], goal[bound]
            require(_positive(value) and _positive(limit), "invalid baseline metrics")
            if value > limit if bound.startswith("max_") else value < limit:
                failures.append(
                    dict(workload_sha256=key, metric=metric, measured=value, limit=limit)
                )
    require(
        all(map(_identity, proofs)) and len(proofs) == len(set(proofs)),
        "missing or reused baseline proofs",
    )
    return dict(
        baseline_sha256=digest(record),
        runtime_sha256=record["runtime_sha256"],
        failed_quality=quality,
        missed_goals=failures,
    )


def assess(
    case: dict,
    source: Path,
    target: Path,
    catalog: dict,
    baseline: dict | None = None,
    *,
    integration: Path | None = None,
    implementation_effort: Path | dict | None = None,
    before: str | None = None,
) -> dict:
    """Only profile_and_tune continues. A config hash cannot authenticate weights or a service."""
    result = dict(
        action="reject",
        diagnostic_only=True,
        device_requested=False,
        deployment_permitted=False,
        operator_change_authorized=False,
    )
    try:
        result.update(
            case_sha256=digest(case),
            submitted_baseline_sha256=digest(baseline) if baseline is not None else None,
        )
        original = catalog
        if implementation_effort is not None:
            checkpoint = case["model"]["weight_index_sha256"]
            require(_identity(checkpoint), "missing checkpoint")
            report = switch_onboarding.calibrate(
                catalog, implementation_effort, before=before, weight_index_sha256=checkpoint
            )
            catalog = report.pop("catalog")
            result["implementation_effort"] = report
        arch = build_architecture(source, target, catalog)
        dst, model = arch["target"], case["model"]
        if "vision_config" in model or any("vision" in w for w in case.get("workloads", [])):
            path = Path(target)
            raw = (path / "config.json" if path.is_dir() else path).read_bytes()
            require(hashlib.sha256(raw).hexdigest() == dst["sha256"], "config drift")
            root = json.loads(raw.decode("utf-8-sig"))
            vision = root.get("vision_config") or root.get("text_config", {}).get("vision_config")
            require(
                isinstance(vision, dict) and digest(model.get("vision_config")) == digest(vision),
                "target vision_config mismatch",
            )
        require(
            model["config_sha256"] == dst["sha256"]
            and model["architecture"] == dst["model_type"]
            and digest(model["structure"]) == digest(dst["features"])
            and ("layer_types" not in model or model["layer_types"] == dst["layer_types"])
            and _identity(model["weight_index_sha256"]),
            "target model/config mismatch",
        )
        result.update(
            source_sha256=arch["source"]["sha256"],
            target_sha256=dst["sha256"],
            catalog_sha256=arch["catalog_sha256"],
            evidence=arch["evidence"],
            changed=arch["changed"],
            removed=arch["removed"],
            excluded=arch["excluded"],
        )
        checkpoint = switch_checkpoint.verify(case, source, target, catalog, arch)
        result["identity_scope"] = "config_only" if checkpoint is None else "pinned_files"
        if checkpoint:
            result["checkpoints"] = checkpoint
            if checkpoint.get("layout_gaps"):
                return dict(
                    result,
                    action="review_checkpoint",
                    layout_gaps=checkpoint["layout_gaps"],
                    reason="resolve auxiliary or unclassified layouts on both checkpoints",
                )
            if checkpoint["tokenizer_changed"] and not checkpoint["target_references"]:
                return dict(
                    result,
                    action="review_tokenizer",
                    reason="tokenizer changed, freeze new target references per workload",
                )
        else:
            requirements = {}
            for side, path in (("source", source), ("target", target)):
                if set(arch[side]["nodes"]).intersection(switch_auxiliary.PREFIXES):
                    raw = Path(path).read_bytes()
                    require(hashlib.sha256(raw).hexdigest() == arch[side]["sha256"], "config drift")
                    requirements[side] = switch_auxiliary.requirements(
                        json.loads(raw.decode("utf-8-sig")), arch[side]
                    )
            if requirements:
                result["auxiliary_requirements"] = requirements
                if baseline is not None:
                    return dict(
                        result,
                        action="review_checkpoint",
                        reason="config-only auxiliary branches require pinned files before baseline",
                    )
        plan = cover(**arch["graph"])
        chosen = []
        for name in plan["selected"]:
            option = catalog["options"][name]
            mode = option["mode"]
            if mode == "reuse":
                route = "reuse"
            elif mode == "adapt":
                route = "configuration" if option.get("kind") == "configuration" else "interface"
            else:
                route = (
                    "operator_review" if option.get("kind") == "operator" else "component_review"
                )
            chosen.append(dict(name=name, mode=mode, route=route, covers=option["covers"]))
        gaps = [item["name"] for item in chosen if item["mode"] != "reuse"]
        result.update(selected=chosen, cost_hours=plan["cost"], integration_gaps=gaps)
        work = switch_adaptation.request(case, result, catalog, layout=dst["layer_types"])
        if implementation_effort is not None and report["changes"]:
            # Keep future/pending entries out of already frozen admission identities.
            work["original_catalog_sha256"] = _digest(original)
            work["implementation_effort_sha256"] = report["applied_sha256"]
            work["implementation_effort_ids"] = report["applied_ids"]
            work["implementation_effort_before"] = report["before"]
        result["request_sha256"] = digest(work)
        if gaps or arch["removed"]:
            result["integration_request"] = work
            if integration is None:
                return dict(
                    result, action="review_integration", reason="check selected changes or removals"
                )
            result["integration"] = switch_adaptation.verify(integration, work, case)
            result["integration_gaps"] = []
        else:
            require(integration is None, "unexpected integration proof for a reuse-only cover")
            require(estimate(case, case["baseline"])["feasible"], "infeasible reuse baseline")
        result["admission_sha256"] = digest([work, result.get("integration")])
        if case.get("synthetic"):
            require(
                baseline is None
                and result.get("integration", {}).get("scope", "offline") == "offline",
                "synthetic model cannot use service evidence",
            )
        if uses_auxiliary(case):
            require(
                baseline is None
                and result.get("integration", {}).get("scope", "offline") == "offline",
                "vision and speculation require offline scope",
            )
        if baseline is None:
            return dict(
                result, action="profile_and_tune", reason="no reviewed baseline, diagnosis only"
            )
        if "auxiliary_layouts" in catalog:
            require_service_data(catalog["auxiliary_layouts"])
        checks = _baseline(case, baseline, result)
        result.update(checks)
        if checks["failed_quality"]:
            return dict(result, action="review_quality", reason="baseline quality failed")
        if checks["missed_goals"]:
            return dict(
                result,
                action="profile_and_tune",
                diagnostic_only=False,
                reason="baseline misses a frozen objective",
            )
        return dict(result, action="keep_baseline", reason="all frozen objectives met")
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        OverflowError,
        SyntaxError,
        AttributeError,
        RecursionError,
    ) as error:
        return dict(result, reason=str(error))
