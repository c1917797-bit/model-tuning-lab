"""Shared identity for paired layouts. Raw prompt, answer and arrival traces stay private."""

from fractions import Fraction
import math
import re
from statistics import median
import switch_hypic
from switch_trial import digest, require

PROTOCOL = "joint-stream/v1"
ARRIVALS = "joint-arrivals/v1"
LIMITS = ("ttft_ratio", "tpot_ratio", "throughput_ratio")
KEYS = ("ttft_ms", "tpot_ms", "throughput_tps")
BOUNDS = ("max_ttft_ms", "max_tpot_ms", "min_throughput_tps")
_AUX_PINS = (
    "vision_config_sha256",
    "speculation_sha256",
    "auxiliary_trace_sha256",
    "hypic_replay_sha256",
)


def uses_auxiliary(case):
    """Recognize extensions in a case or serialized protocol, even if explicitly empty."""
    return (
        any(k in case for k in ("speculation", "vision_config", "hypic_replay", *_AUX_PINS))
        or any(k in case.get("model", {}) for k in ("vision_config", "visual_processor_sha256"))
        or any("vision" in w for w in case.get("workloads", ()))
    )


def _auxiliary_pins(case, policy):
    if not uses_auxiliary(case):
        return {}
    require(policy["scope"] == "offline", "auxiliary planning is offline only")
    require(
        not any(
            k in case
            for k in (
                "vision_config",
                "vision_config_sha256",
                "speculation_sha256",
                "hypic_replay_sha256",
            )
        ),
        "misplaced auxiliary identity",
    )
    pins = {}
    if "hypic_replay" in case:
        pins["hypic_replay_sha256"] = switch_hypic.demand(case)["hypic_replay_sha256"]
    if "auxiliary_trace_sha256" in case:
        pins["auxiliary_trace_sha256"] = case["auxiliary_trace_sha256"]
    if "visual_processor_sha256" in case["model"]:
        require("auxiliary_trace_sha256" in pins, "missing visual processor trace binding")
    if "vision_config" in case["model"]:
        vision = case["model"]["vision_config"]
        require(type(vision) is dict, "missing vision_config")
        pins["vision_config_sha256"] = digest(vision)
    if "speculation" in case:
        spec = case["speculation"]
        require(
            type(spec) is dict
            and spec.get("schema") == "switch-speculation/v1"
            and type(spec.get("capability")) is dict
            and all(
                spec.get(k) == policy[k] for k in ("runtime_sha256", "references", "output_mode")
            ),
            "inconsistent speculation identity",
        )
        # A request already pins the complete case, including cutoff and history.
        # A workload describes the mechanism, never the observations used to rank it.
        pins["speculation_sha256"] = digest([spec["schema"], spec["capability"]])
    return pins


def transition_keys(data):
    """Keep legacy unbound trials separate from a specific reviewed cover."""
    keys = ("transition_sha256", "implementation_sha256")
    if "tokenizer_bundle_sha256" in data or "weights_sha256" in data:
        keys += ("tokenizer_bundle_sha256", "weights_sha256")
    if not any(k in data for k in keys):
        return {}
    require(
        all(
            isinstance(data.get(k), str)
            and re.fullmatch("[a-f0-9]{64}", data[k])
            and data[k] != "0" * 64
            for k in keys
        ),
        "incomplete transition identity",
    )
    return {k: data[k] for k in keys}


def _positive(v):
    return type(v) in (float, int) and math.isfinite(v) and v > 0


def validate_goals(case):
    if "baseline_goals" not in case:
        return
    goals, loads = case["baseline_goals"], case["workloads"]
    require(
        isinstance(goals, list)
        and len(goals) == len(loads)
        and all(
            isinstance(g, dict)
            and g.get("workload_sha256") == digest(w)
            and all(_positive(g.get(k)) for k in BOUNDS)
            for w, g in zip(loads, goals)
        ),
        "missing, invalid or mismatched absolute goals",
    )


def score_cell(control, treatment, limits, goal=None):
    """Keep the original three GP tasks but train on the tighter signed slack."""
    require(
        all(_positive(arm.get(k)) for arm in (control, treatment) for k in KEYS)
        and all(_positive(limits.get(k)) for k in LIMITS),
        "invalid joint measurements",
    )
    ratios = [treatment[k] / control[k] for k in KEYS]
    gain = ratios[2] - 1
    relative = [
        limits[LIMITS[0]] - ratios[0],
        limits[LIMITS[1]] - ratios[1],
        1 + gain - limits[LIMITS[2]],
    ]
    require(gain > -1 and all(map(math.isfinite, relative)), "invalid ratios")
    if goal is None:
        return dict(gain=gain, margins=relative)
    absolute, failures = [], []
    for metric, bound, sign in zip(KEYS, BOUNDS, (-1, -1, 1)):
        limit, value = goal[bound], treatment[metric]
        slack = sign * (value - limit)
        absolute.append(slack / limit)
        if slack < 0:
            failures.append(dict(metric=metric, measured=value, limit=limit, gap=-slack))
    require(all(map(math.isfinite, absolute)), "invalid goal margins")
    return dict(
        gain=gain,
        relative_margins=relative,
        absolute_margins=absolute,
        margins=list(map(min, relative, absolute)),
        missed_goals=failures,
    )


def protocol_for(case):
    return ARRIVALS if case.get("traffic") is not None else PROTOCOL


def traffic_contract(case, policy):
    if case.get("traffic") is None:
        return None
    return dict(
        trace_sha256=digest(case["traffic"]),
        counts=[r["concurrency"] for r in case["traffic"]],
        windows=[[r["arrivals_ms"][0], r["arrivals_ms"][-1]] for r in case["traffic"]],
        cache_targets=[r["cache_hit_rate"] for r in case["traffic"]],
        batch_timeout_ms=case.get("batch_timeout_ms", 0),
        cache_rate_tolerance=policy.get("cache_rate_tolerance", 0),
    )


def prefill_mode(case):
    """Unspecified current cases use the planner default. Archived absence is unverified."""
    mode = case.get("chunked_prefill", True)
    require(type(mode) is bool, "invalid chunked_prefill mode")
    return mode


def activation_settings(scope, cfg):
    """Keep the original candidate ID but bind an explicitly selected mode at activation."""
    require("chunked_prefill" not in cfg, "ambiguous chunked_prefill configuration")
    require("hypic_replay_sha256" not in cfg, "ambiguous HYPIC configuration")
    if "hypic_replay" in scope or "hypic_replay_sha256" in scope:
        require(
            not ("hypic_replay" in scope and "hypic_replay_sha256" in scope),
            "ambiguous HYPIC contract",
        )
        pin = (
            digest(scope["hypic_replay"])
            if "hypic_replay" in scope
            else scope["hypic_replay_sha256"]
        )
        require(
            isinstance(pin, str) and re.fullmatch("[a-f0-9]{64}", pin) and pin != "0" * 64,
            "invalid HYPIC activation",
        )
        cfg = dict(cfg, hypic_replay_sha256=pin)
    if "chunked_prefill" in scope:
        return dict(cfg, chunked_prefill=prefill_mode(scope))
    return cfg


def _hybrid_pipeline(model, control, treatment):
    dims = model["structure"]
    if not (dims["linear_layers"] and dims["full_layers"]):
        return False
    counts = (control.get("pp"), treatment.get("pp"))
    require(all(type(pp) is int and pp > 0 for pp in counts), "invalid pipeline count")
    return max(counts) > 1


def _pipeline(model, control, treatment, layers):
    """Rebuild both contiguous equal-depth partitions used by switch_space._cache_stage."""
    dims = model["structure"]
    n = dims["num_hidden_layers"]
    require(
        _hybrid_pipeline(model, control, treatment)
        and all(type(v) is int and v > 0 for v in (n, dims["full_layers"], dims["linear_layers"]))
        and type(layers) is list
        and len(layers) == n == dims["full_layers"] + dims["linear_layers"]
        and layers.count("full_attention") == dims["full_layers"]
        and layers.count("linear_attention") == dims["linear_layers"]
        and layers == model.get("layer_types", layers),
        "invalid hybrid pipeline layout",
    )

    def stages(pp):
        require(n % pp == 0, "uneven pipeline partition")
        depth = n // pp
        rows = []
        for start in range(0, n, depth):
            full = layers[start : start + depth].count("full_attention")
            rows.append(dict(full_layers=full, linear_layers=depth - full))
        return rows

    return dict(
        layer_types=layers.copy(),
        control=stages(control["pp"]),
        treatment=stages(treatment["pp"]),
    )


def pipeline_compatibility(case, cfg, p):
    """Compare frozen stage pressure and order, including a pipelined control."""
    model, control = case["model"], case["baseline"]
    if not _hybrid_pipeline(model, control, cfg):
        return "compatible" if "pipeline" not in p else "pipeline_mismatch"
    if "layer_types" not in model or "pipeline" not in p:
        return "pipeline_unknown"
    target = _pipeline(model, control, cfg, model["layer_types"])
    if digest(p["pipeline"]) != digest(target):
        return "pipeline_mismatch"
    return "compatible"


def contract(case, policy, profile, cfg):
    model, control = case["model"], case["baseline"]
    extra = {}
    if "layer_types" in model and _hybrid_pipeline(model, control, cfg):
        extra["pipeline"] = _pipeline(model, control, cfg, model["layer_types"])
    return dict(
        name=protocol_for(case),
        hardware=case["hardware"],
        control=case["baseline"],
        treatment=cfg,
        chunked_prefill=prefill_mode(case),
        workloads=case["workloads"],
        weight_index_sha256=case["model"]["weight_index_sha256"],
        config_sha256=case["model"]["config_sha256"],
        output_mode=policy["output_mode"],
        references=policy["references"],
        runtime_sha256=policy["runtime_sha256"],
        scope=policy["scope"],
        limits={k: policy[k] for k in LIMITS},
        dominant=profile["dominant"],
        traffic=traffic_contract(case, policy),
        **transition_keys(policy),
        **_auxiliary_pins(case, policy),
        **({"baseline_goals": case["baseline_goals"]} if "baseline_goals" in case else {}),
        **extra,
    )


def target_for(model, protocol):
    # Preserve the exact signature of v1 fixed batches. Even older v1 receipts
    # with a forecast attached cannot be mistaken for an executed arrival trace.
    p = protocol
    if "pipeline" in p:
        saved = p["pipeline"]
        require(type(saved) is dict, "missing pipeline layout")
        recomputed = _pipeline(model, p["control"], p["treatment"], saved.get("layer_types"))
        require(digest(saved) == digest(recomputed), "pipeline stage counts changed")
    auxiliary = {k: p[k] for k in _AUX_PINS if k in p}
    if uses_auxiliary(p) or "vision_config" in model or "visual_processor_sha256" in model:
        require(p["scope"] == "offline", "auxiliary planning is offline only")
        require(
            "visual_processor_sha256" not in model or "auxiliary_trace_sha256" in auxiliary,
            "missing visual processor trace binding",
        )
        require(
            "speculation" not in p
            and "hypic_replay" not in p
            and "vision_config" not in p
            and all(
                isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v) and v != "0" * 64
                for v in auxiliary.values()
            ),
            "invalid auxiliary identity",
        )
        if (
            "vision_config_sha256" in auxiliary
            or "vision_config" in model
            or any("vision" in w for w in p["workloads"])
        ):
            require(
                "vision_config" in model
                and auxiliary.get("vision_config_sha256") == digest(model["vision_config"]),
                "unbound visual workload",
            )
    signature = digest(
        [
            p["name"],
            p["hardware"],
            p["control"],
            p["workloads"],
            p["weight_index_sha256"],
            p["config_sha256"],
            p["output_mode"],
            p["references"],
            p["runtime_sha256"],
            p["scope"],
            *(p["limits"][k] for k in LIMITS),
            p["dominant"],
            p.get("traffic"),
            *([p["baseline_goals"]] if "baseline_goals" in p else []),
            *transition_keys(p).values(),
            *([auxiliary] if auxiliary else []),
            *([p["pipeline"]] if "pipeline" in p else []),
            *([{"chunked_prefill": prefill_mode(p)}] if "chunked_prefill" in p else []),
        ]
    )
    cfg = p["treatment"]
    return dict(
        model=model["name"],
        architecture=model["architecture"],
        soc=p["hardware"]["soc"],
        dtype=model["dtype"],
        framework=model["framework"],
        structure=model["structure"],
        workload="joint-" + p["scope"] + "-" + signature,
        strategy="layout-" + digest(cfg),
        knob=1,
        tp=cfg["tp"],
        **{
            k: max(w[k] for w in p["workloads"]) for k in ("input_tokens", "output_tokens", "batch")
        },
    )


def memory_target(case, policy, profile, cfg):
    return target_for(case["model"], contract(case, policy, profile, cfg))


def gain_basis(results, *, paired_stream=False):
    """Keep the verified decimal inputs for threshold tests, separate from the signed score."""
    if paired_stream:
        # A standalone paired stream has one verified median rate per arm.
        return [
            (1, [results["control"]["throughput_tps"]], [results["treatment"]["throughput_tps"]])
        ]
    if "wall" in results:
        # A concurrent run has one makespan per arm. Use its recorded rates,
        # not a sum of overlapping classes or a median of paired ratios.
        wall = results["wall"]
        return [
            (
                1,
                [r["throughput_tps"] for r in wall["control"]],
                [r["throughput_tps"] for r in wall["treatment"]],
            )
        ]
    return [
        (
            r["workload"]["weight"],
            [r["control"]["throughput_tps"]],
            [r["treatment"]["throughput_tps"]],
        )
        for r in results["cells"]
    ]


def comparison_gain(basis):
    """Compare exact ratios of recorded rates without rounding signed gains or using epsilon."""

    def rate(values):
        return median(Fraction(str(v)) for v in values)

    weight = total = Fraction(0)
    for w, control, treatment in basis:
        w = Fraction(str(w))
        weight += w
        total += w * (rate(treatment) / rate(control) - 1)
    return total / weight


def summarize(cells, limits, goals=None, wall=None):
    """Same score from raw receipt summaries or the reviewed ledger. Never sum concurrent durations."""
    relative = True
    absolute = None if goals is None else True
    for i, cell in enumerate(cells):
        score = score_cell(cell["control"], cell["treatment"], limits, goals[i] if goals else None)
        require(all(cell.get(k) == v for k, v in score.items()), "changed joint margins")
        relative &= min(score.get("relative_margins", score["margins"])) >= 0
        if goals:
            absolute &= not score["missed_goals"]
    margins = list(map(min, zip(*(r["margins"] for r in cells))))
    weighted = sum(r["gain"] * r["workload"]["weight"] for r in cells) / sum(
        r["workload"]["weight"] for r in cells
    )
    gain = weighted
    if wall is not None:
        medians = []
        for arm in ("control", "treatment"):
            require(
                wall[arm]
                and all(
                    type(r["tokens"]) is int
                    and r["tokens"] > 0
                    and _positive(r["wall_ms"])
                    and _positive(r["throughput_tps"])
                    and r["throughput_tps"] == 1000 * r["tokens"] / r["wall_ms"]
                    for r in wall[arm]
                ),
                "invalid arm makespan",
            )
            medians.append(median(r["throughput_tps"] for r in wall[arm]))
        gain = medians[1] / medians[0] - 1
        slack = 1 + gain - limits["throughput_ratio"]
        margins[2] = min(margins[2], slack)
        relative &= slack >= 0
    require(math.isfinite(gain) and gain > -1, "invalid joint gain")
    return dict(
        gain=gain,
        weighted_class_gain=weighted,
        relative_pass=relative,
        absolute_pass=absolute,
        margins=margins,
    )


def validate_trace(protocol, data):
    """Audit the non-sensitive per-round summaries. Raw streams stay with the reviewer."""
    mix = protocol["traffic"]
    rows = data["cells"]
    n = protocol["repetitions"]
    require(
        isinstance(mix, dict)
        and isinstance(n, int)
        and 3 <= n <= 10
        and len(mix["counts"]) == len(mix["cache_targets"]) == len(rows) == len(mix["windows"])
        and "wall" in data
        and "content_sha256" in data,
        "incomplete traffic evidence",
    )
    tol = mix["cache_rate_tolerance"]
    require(type(tol) in (float, int) and 0 <= tol <= 1, "invalid cache rate tolerance")
    for arm in ("control", "treatment"):
        require(len(data["wall"][arm]) == n, "incomplete arrival repeats")
        require(
            min(sum(mix["counts"]), protocol[arm]["concurrency"]) <= 128, "unsupported worker count"
        )
        for i, row in enumerate(rows):
            batch = mix["counts"][i]
            w = row["workload"]
            require(
                type(batch) is int and w["batch"] <= batch <= 65536 and len(row["trace"][arm]) == n,
                "missing arrival observations",
            )
            tokens = batch * w["input_tokens"]
            desired = mix["cache_targets"][i] if protocol[arm]["prefix_cache"] else 0
            first, last = mix["windows"][i]
            for record in row["trace"][arm]:
                hits = record["cached_tokens"]
                queue = record["queue_p95_ms"]
                count = record["tokens"]
                end = record["end_ms"]
                span = end - first
                require(
                    type(count) is int
                    and 2 * batch <= count <= batch * w["output_tokens"]
                    and (
                        data["hard_failures"]
                        or protocol["output_mode"] == "natural"
                        or count == batch * w["output_tokens"]
                    )
                    and record["start_ms"] == first
                    and 0 <= first <= last < end < 3600000
                    and all(_positive(record[k]) for k in KEYS)
                    and record["throughput_tps"] == 1000 * count / span
                    and max(record["ttft_ms"], record["tpot_ms"]) <= span + 1e-8,
                    "invalid class window",
                )
                require(
                    type(hits) is int
                    and 0 <= hits <= tokens
                    and (protocol[arm]["prefix_cache"] or not hits)
                    and record["cache_hit_rate"] == hits / tokens
                    and abs(hits - desired * tokens) <= tol * tokens + 0.5
                    and type(queue) in (int, float)
                    and math.isfinite(queue)
                    and 0 <= queue <= record["ttft_ms"] + 1e-8,
                    "changed cache or queue observations",
                )
            require(
                all(median(r[k] for r in row["trace"][arm]) == row[arm][k] for k in KEYS),
                "inconsistent class medians",
            )
        for j, r in enumerate(data["wall"][arm]):
            samples = [row["trace"][arm][j] for row in rows]
            duration = max(s["end_ms"] for s in samples) - min(s["start_ms"] for s in samples)
            require(
                r["tokens"] == sum(s["tokens"] for s in samples)
                and r["wall_ms"] == duration
                and r["throughput_tps"] == 1000 * r["tokens"] / duration,
                "wall rate disagrees with class windows",
            )
    if not data["hard_failures"]:
        require(
            len({r["tokens"] for arm in ("control", "treatment") for r in data["wall"][arm]}) == 1,
            "inconsistent arrival outputs",
        )
