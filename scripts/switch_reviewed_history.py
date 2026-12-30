"""Audit selected reviewed summaries offline. Never import them as service labels.

The ledger authenticates local YAML, not the contents of external archives.
No command or path recorded in an experiment is followed.
"""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import switch_memory as memory
from switch_trial import digest, require

ROOT = memory.ROOT
RECORDS = {
    "stable30": ("exp-20261221-qwen38-stable30", "accepted", "Qwen3.8-27B"),
    "rebuild": ("exp-20261221-qwen38-rebuild", "accepted", "Qwen3.8-27B"),
    "engine": ("exp-20261229-switch-engine", "inconclusive", "Qwen3.6-27B to Qwen3.8-27B"),
    "row_cut": ("exp-20261229-switch-cch910", "rejected", "Qwen3.6-27B layer 3 K/V only"),
}
CASES = {"b4s": (4096, 1, 6), "b4b": (4096, 32, 4), "b8s": (8192, 1, 6), "b8b": (8192, 32, 4)}
BOUNDARIES = {
    "sw4s": "rejected",
    "es4s": "rejected",
    "ds4b": "failed",
    "h4b": "failed",
    "f8s": "failed",
    "fs4s": "inconclusive",
    "probe30": "partial-component",
}
_HALF_UNIT = Fraction(1, 2_000_000)  # six decimal places, both milliseconds and percentage points


def _positive(v):
    require(memory._finite(v) and v > 0, "invalid positive observation")
    return Fraction(str(v))


def _ratio(base, trial, pairs, reported):
    # Bound the independent rounding of the archived means and printed gain.
    spread = pairs * _HALF_UNIT
    require(trial > spread and base > spread, "invalid mean interval")
    low = 100 * ((base - spread) / (trial + spread) - 1)
    high = 100 * ((base + spread) / (trial - spread) - 1)
    require(
        low - _HALF_UNIT <= _positive(reported) <= high + _HALF_UNIT,
        "gain disagrees with paired means",
    )
    return float(100 * (base / trial - 1))


def _stable(rec, row, rebuild):
    env, protocol = rec["environment"], rec["protocol"]
    runtime = env["runtime_topology"]
    steady = rec["results"]["steady"]
    points = steady["workloads"] if rebuild else steady
    inputs = protocol["workloads" if rebuild else "inputs"]
    framework = row["samples"][0]["target"]["framework"]
    require(
        row["category"] == "paired"
        and len(row["samples"]) == 4
        and runtime["tp"] == 4
        and runtime["chunked_prefill"] is True
        and runtime["async_scheduling"] is False
        and runtime["max_num_batched_tokens"] == 8064
        and framework == "vllm=0.30.0|vllm_ascend=0.30.0|cann=9.2.1"
        and inputs["input_per_request" if rebuild else "per_request"] == [4096, 8192]
        and inputs["batch"] == [1, 32]
        and inputs["seed"] == 0
        and inputs["temperature"] == 0
        and (not rebuild or set(points) == set(CASES))
        and steady["token_mismatches"] == 0
        and steady["compared_tokens"] == 23488
        and protocol["repetitions"] == {"bs1": 6, "bs32": 4},
        "different stable30 conditions",
    )
    rows = []
    total_base = total_trial = Fraction(0)
    for (key, (length, b, n)), sample in zip(CASES.items(), row["samples"]):
        point = points[key]
        target = sample["target"]
        require(
            sample["same_model_only"]
            and sample["matched"]
            and (target["batch"], target["input_tokens"], target["output_tokens"])
            == (b, length, 16)
            and point["pairs"] == n
            and 30 <= _positive(point["floor_pct"]) <= _positive(point["gain_pct"])
            and point["gain_pct"] / 100 == sample["gain"],
            "different stable30 group or threshold",
        )
        item = dict(
            batch=b,
            input_tokens=length,
            output_tokens=16,
            pairs=n,
            reported_gain_pct=point["gain_pct"],
            floor_pct=point["floor_pct"],
        )
        if rebuild:
            base, trial = (_positive(point[k + "_mean_ms"]) for k in ("baseline", "candidate"))
            require(
                point["compared_tokens"] == (480 if b == 1 else 11264)
                and memory.SHA.fullmatch(point["timing_sha256"])
                and point["timing_sha256"] != "0" * 64,
                "inconsistent token coverage or timing reference",
            )
            item.update(
                baseline_mean_ms=float(base),
                candidate_mean_ms=float(trial),
                recomputed_gain_pct=_ratio(base, trial, 1, point["gain_pct"]),
                compared_tokens=point["compared_tokens"],
                timing_sha256=point["timing_sha256"],
            )
            total_base += base * n
            total_trial += trial * n
        rows.append(item)
    pooled = steady["pooled_gain_pct"]
    require(
        min(x["reported_gain_pct"] for x in rows)
        <= _positive(pooled)
        <= max(x["reported_gain_pct"] for x in rows),
        "pooled gain outside groups",
    )
    out = dict(
        protocol="offline-batch",
        strategy="stable30",
        tp=4,
        framework=framework,
        chunked_prefill=True,
        async_scheduling=False,
        max_num_batched_tokens=8064,
        pairs=20,
        compared_tokens=23488,
        token_mismatches=0,
        workloads=rows,
        reported_pooled_gain_pct=pooled,
        recomputed_pooled_gain_pct=None,
        active_card_ns_lower_estimate=None,
        raw_pairs_verified=False,
        scope="reviewed_same_model_only",
    )
    if rebuild:
        require(
            steady["pairs"] == steady["qualified"] == 20
            and steady["passed"] is True
            and steady["floor_pct"] == min(x["floor_pct"] for x in rows)
            and len({x["timing_sha256"] for x in rows}) == len(CASES)
            and sum(x["compared_tokens"] for x in points.values()) == 23488,
            "incomplete rebuild",
        )
        out["recomputed_pooled_gain_pct"] = _ratio(total_base, total_trial, 20, pooled)
        out["active_card_ns_lower_estimate"] = int(
            4 * (total_base + total_trial - 40 * _HALF_UNIT) * 1_000_000
        )
        out["active_card_ns_estimate"] = int(4 * (total_base + total_trial) * 1_000_000)
        out["cost_scope"] = "paired_forward_means_only_not_lease"
    else:
        require(
            len(row["boundaries"]) == len(BOUNDARIES)
            and {x["case"]: x["decision"] for x in row["boundaries"]} == BOUNDARIES,
            "changed stable30 boundary",
        )
        details = rec["results"]["boundary"]
        require(
            len(details) == len(BOUNDARIES)
            and all(isinstance(d["reason"], str) and d["reason"].strip() for d in details),
            "missing failure context",
        )
        out["boundaries"] = [
            {k: entry[k] for k in ("case", "decision", "reason")} for entry in details
        ]
    return out


def _engine(rec, row):
    env, p, d = rec["environment"], rec["protocol"], rec["results"]
    plan = d["plan_sha256"]
    for k in ("config_sha256", "index_sha256", "tokenizer_sha256"):
        require(
            all(memory.SHA.fullmatch(env[s][k]) for s in ("source", "target"))
            and env["source"][k] != env["target"][k],
            "different model identity required",
        )
    require(
        p["mode"] == "engine"
        and p["plan_sha256"] == plan
        and memory.SHA.fullmatch(plan)
        and memory.SHA.fullmatch(d["evidence"])
        and env["runtime_topology"]["tp"] == 4
        and p["repetitions"] == 4
        and p["warmup"] == 1
        and p["budget"] == 2
        and p["generation"]
        == dict(
            temperature=0, seed=0, max_tokens=16, thinking=False, prefix_cache=False, eager=True
        )
        and d["deployment_permitted"] is False
        and d["complete"] is True,
        "different engine experiment",
    )
    resources = d["resources"]
    require(
        resources["cards"] == 4
        and len(rec["reservation_seconds"]) == 2
        and sum(map(_positive, rec["reservation_seconds"])) == resources["owner_seconds"]
        and resources["npu_seconds"] == 4 * resources["owner_seconds"],
        "invalid whole-run engine cost",
    )
    table = d["paired_medians_s"]
    require(
        set(table) == {"source", "target"}
        and len(d["feedback"]) == 2
        and d["batch_choices"] == [4, 8]
        and len(row["screening_only"]) == 5,
        "wrong engine selection",
    )
    out = {}
    for side, widths in (("source", [2, 4, 8]), ("target", [4, 8])):
        require([v["batch"] for v in table[side]] == widths, "wrong batch order")
        out[side] = []
        for i, v in enumerate(table[side]):
            require(
                v["matched"] is True
                and v["correct"] == 8
                and v["output_tokens"] == 23
                and _positive(v["control"]) > 0
                and _positive(v["treatment"]) > 0,
                "incomplete matched engine result",
            )
            gain = v["control"] / v["treatment"] - 1
            if side == "target":
                f = d["feedback"][i]
                require(
                    f["width"] == v["batch"] and f["matched"] is True and f["gain"] == gain,
                    "engine feedback disagrees with pair",
                )
            out[side].append(
                dict(
                    batch=v["batch"], control_s=v["control"], treatment_s=v["treatment"], gain=gain
                )
            )
    return dict(
        **out,
        scope="screening_only",
        protocol="engine",
        tp=4,
        requests=8,
        max_tokens=16,
        prefix_cache=False,
        generation_eager=True,
        correct_per_group=8,
        matched=True,
        pairs_per_setting=4,
        raw_pairs_verified=False,
        plan_sha256=plan,
        result_sha256=d["evidence"],
        total_card_seconds=resources["npu_seconds"],
        identity_sha256={k: digest(env[k]) for k in ("source", "target")},
    )


def _negative(rec, row):
    data = rec["results"]
    steady, bound = data["steady"], data["boundary"]
    require(
        row["category"] == "negative"
        and rec["protocol"]["repetitions"] == 8
        and bound["rows"] == [32, 16, 8, 4, 2, 1]
        and bound["byte_equal_count"] == 0
        and bound["target_runs"] == 0
        and _positive(bound["max_abs_each"]) > 0
        and len(steady["candidate_median_ms"]) == 6
        and _positive(steady["control_median_ms"]) > 0
        and all(_positive(x) > 0 for x in steady["candidate_median_ms"]),
        "changed failed projection",
    )
    return dict(
        scope="correctness_veto",
        protocol="projection",
        target_runs=0,
        matched=False,
        max_abs_each=bound["max_abs_each"],
        control_median_ms=steady["control_median_ms"],
        rejected=[
            dict(rows=width, median_ms=t)
            for width, t in zip(bound["rows"], steady["candidate_median_ms"])
        ],
    )


def audit(root=ROOT):
    """Check summaries against a current review snapshot. Unknown review dates stay absent."""
    try:
        return _audit(Path(root))
    except (KeyError, IndexError, TypeError, AttributeError, ArithmeticError) as exc:
        raise ValueError("invalid or incomplete archived summary") from exc


def _audit(root):
    rows = {r["id"]: r for r in memory.inventory(root)}
    report = dict(
        schema="switch-reviewed-history/v1",
        service_training=False,
        query_rewrite_measured=False,
        deployment_permitted=False,
        device_requested=False,
        external_archives_verified=False,
    )
    for name, (key, decision, model) in RECORDS.items():
        row = rows.get(key)
        require(
            row and row["review"] == "adopted" and row["decision"] == decision,
            "unreviewed or different record",
        )
        path = root / ".agents" / "experiments" / (key + ".yaml")
        text = path.read_text(encoding="utf-8")
        require(
            hashlib.sha256(text.encode()).hexdigest() == row["sha256"], "changed inventory record"
        )
        rec = memory.lessons.mapping(text, key)
        env = rec["environment"]
        artifacts = list(memory._hashes(rec))
        require(
            rec["status"] == "completed"
            and rec["schema"] == "model-tuning-experiment/v1"
            and env["model"] == model
            and env["hardware_topology"]["soc"] == "Ascend910B4"
            and env["dtype_or_quantization"] == "BF16"
            and artifacts,
            "unexpected reviewed identity",
        )
        if name == "engine":
            details = _engine(rec, row)
        elif name == "row_cut":
            details = _negative(rec, row)
        else:
            details = _stable(rec, row, name == "rebuild")
        report[name] = dict(
            **details,
            id=key,
            source_sha256=row["sha256"],
            evidence_sha256=artifacts,
            model=model,
            soc="Ascend910B4",
            dtype="BF16",
            decision=decision,
            review=row["review"],
            date=row["date"],
            dated=row["dated"],
            available=row["available"] if row["dated"] else None,
            review_by=row["review_by"],
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        print(json.dumps(audit(), sort_keys=True, allow_nan=False, indent=2))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(f"local archive review failed ({type(exc).__name__})")
