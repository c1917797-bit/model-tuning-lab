"""Bounded joint topology and scheduler design. No runtime or device discovery."""

from collections import Counter
from itertools import product
import math
import re

import switch_hypic
import switch_speculation
import switch_vision_layout
import switch_visual_tokens


AXES = (
    "tp",
    "dp",
    "pp",
    "batch",
    "concurrency",
    "max_model_len",
    "max_num_seqs",
    "max_num_batched_tokens",
    "kv_cache_gib",
    "graph",
    "mtp",
    "prefill_chunk",
    "gdn",
    "prefix_cache",
)
_TOPOLOGY = AXES[:3]
_FLAGS = ("graph", "gdn", "prefix_cache")
_BYTES = {"BF16": 2, "FP16": 2, "FP32": 4}
_GIB = 2**30


def _check(ok, field):
    if not ok:
        raise ValueError(f"invalid switch space: {field}")


def _integer(value, field, low=1, high=2**31 - 1):
    _check(type(value) is int and low <= value <= high, field)


def _positive(value, field):
    _check(type(value) in (float, int) and 0 < value <= 2**31, field)


def _axis(key, value):
    if key in _FLAGS:
        _integer(value, key, 0, 1)
    else:
        _integer(value, key, 0 if key == "mtp" else 1)


def _config(cfg):
    _check(isinstance(cfg, dict) and set(cfg) == set(AXES), "configuration fields")
    for key in AXES:
        _axis(key, cfg[key])


def _validate(case):
    _check(isinstance(case, dict) and case.get("schema") == "switch-space/v1", "schema")
    _check("hypic_replay_sha256" not in case, "supply the replay declaration, not just its hash")
    _check(type(case.get("chunked_prefill", True)) is bool, "chunked_prefill")
    for key in ("model", "hardware", "limits"):
        _check(isinstance(case.get(key), dict), key)
    model, hw, limits = case["model"], case["hardware"], case["limits"]
    for key in ("name", "architecture", "framework", "dtype"):
        _check(isinstance(model.get(key), str) and model[key].strip(), key)
    _check(model["dtype"] in _BYTES, "dtype")
    for key in ("config_sha256", "weight_index_sha256"):
        value = model.get(key)
        _check(
            isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) and value != "0" * 64,
            key,
        )
    _integer(model.get("parameter_count"), "parameter_count", high=10**15)
    _integer(model.get("max_position_embeddings"), "max_position_embeddings")
    dims = model.get("structure")
    _check(isinstance(dims, dict), "structure")
    for key in (
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
    ):
        _integer(dims.get(key), key)
    for key in ("mtp_layers", "full_layers", "linear_layers", "num_experts"):
        _integer(dims.get(key), key, 0)
    _check(
        dims["full_layers"] + dims["linear_layers"] == dims["num_hidden_layers"], "attention layout"
    )
    if "layer_types" in model:
        layout = model["layer_types"]
        _check(
            isinstance(layout, list)
            and len(layout) == dims["num_hidden_layers"]
            and layout.count("full_attention") == dims["full_layers"]
            and layout.count("linear_attention") == dims["linear_layers"],
            "layer_types",
        )
    _check(dims["num_attention_heads"] % dims["num_key_value_heads"] == 0, "GQA")
    if dims["num_experts"]:
        # Qwen3-Next can keep the entire model resident on one rank per replica.
        # An expert count is not an expert placement or a sharding contract.
        _check(
            model["architecture"] == "qwen3_next" and dims["linear_layers"],
            "MoE needs an expert placement model",
        )
    if dims["linear_layers"]:
        for key in (
            "linear_num_key_heads",
            "linear_num_value_heads",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_conv_kernel_dim",
        ):
            _integer(dims.get(key), key)
        _check(
            dims["linear_num_value_heads"] % dims["linear_num_key_heads"] == 0, "linear head layout"
        )
    _check(isinstance(hw.get("soc"), str) and hw["soc"].strip(), "soc")
    for key in ("devices", "tp_group_size"):
        _integer(hw.get(key), key)
    _check(hw["devices"] % hw["tp_group_size"] == 0, "uniform TP groups")
    for key in ("hbm_gib", "reserve_gib", "runtime_gib"):
        _positive(hw.get(key), key)
    _check(type(hw.get("allow_pp")) is bool, "hardware.allow_pp")
    keys = {"dp1_only", "pp1_only", "allow_graph", "allow_mtp", "allow_gdn", "allow_prefix_cache"}
    _check(
        keys <= set(limits) <= keys | {"allow_tp", "allow_dp", "allow_pp"}
        and all(type(v) is bool for v in limits.values()),
        "limits",
    )
    loads = case.get("workloads")
    _check(isinstance(loads, list) and 1 <= len(loads) <= 256, "workloads")
    dimensions = ("input_tokens", "output_tokens", "batch")
    seen = set()
    visual = switch_visual_tokens.inspect(case)
    for w in loads:
        _check(set(w) - {"vision"} == {*dimensions, "weight"}, "workload fields")
        for key in dimensions:
            _integer(w[key], key)
        _positive(w["weight"], "weight")
        row = tuple(w[key] for key in dimensions)
        if "vision" in w:
            row += tuple((item["kind"], *item["grid_thw"]) for item in w["vision"]["items"])
        _check(row not in seen, "duplicate workload")
        seen.add(row)
    _config(case.get("baseline"))
    switch_speculation.validate(case)
    tower = 0
    if "vision_config" in model:
        shapes = switch_vision_layout.expected(model["vision_config"], dims["hidden_size"])
        tower = sum(math.prod(shape) for shape in shapes.values())
        _check(tower < model["parameter_count"], "parameter_count must include the vision tower")
    return dict(
        batch=max(w["batch"] for w in loads),
        longest_input=max(w["input_tokens"] for w in loads),
        length=max(w["input_tokens"] + w["output_tokens"] for w in loads),
        tower=tower,
        visual=visual,
        **(switch_hypic.demand(case) if "hypic_replay" in case else {}),
    )


def _cache_stage(model, pp, kv, state):
    """Heaviest equal-depth stage, or a tight bound across all layer orders."""
    d = model["structure"]
    depth = d["num_hidden_layers"] // pp
    if pp == 1:
        basis, index, full = "single_stage", 0, d["full_layers"]
    elif "layer_types" in model:
        basis = "contiguous_equal_depth"
        layout = model["layer_types"]
        counts = [
            layout[start : start + depth].count("full_attention")
            for start in range(0, len(layout), depth)
        ]
        index = max(range(pp), key=lambda i: counts[i] * (kv - state))
        full = counts[index]
    else:
        # For f full layers the cost is depth*state + f*(kv-state). Both
        # endpoints can occur, but full and linear counts must sum to depth.
        basis, index = "unknown_order_bound", None
        lower = max(0, depth - d["linear_layers"])
        upper = min(depth, d["full_layers"])
        full = upper if kv >= state else lower
    return dict(basis=basis, index=index, full_layers=full, linear_layers=depth - full)


def _cache(model, cfg):
    """Integer byte counts for one rank at full occupancy, before safety margins."""
    d = model["structure"]
    size = _BYTES[model["dtype"]]
    tp, slots, seqs = cfg["tp"], cfg["mtp"], cfg["max_num_seqs"]
    tokens = seqs * ((cfg["max_model_len"] + 15) // 16 * 16)
    kv = 2 * tokens * d["head_dim"] * (d["num_key_value_heads"] // tp) * size
    conv = recurrent = 0
    if d["linear_layers"]:
        v = d["linear_num_value_heads"] // tp
        k = d["linear_num_key_heads"] // tp
        dk, dv = d["linear_key_head_dim"], d["linear_value_head_dim"]
        copies = seqs * (1 + slots)
        conv = copies * d["linear_conv_kernel_dim"] * (2 * k * dk + v * dv) * size
        recurrent = copies * v * dk * dv * 4
    stage = _cache_stage(model, cfg["pp"], kv, conv + recurrent)
    # Draft slots govern snapshots. They do not specify the number or type
    # of resident MTP layers. Budget all declared layers using the larger cost.
    mtp = d["mtp_layers"] * max(kv, conv + recurrent) if slots else 0
    sizes = dict(
        kv=stage["full_layers"] * kv,
        conv=stage["linear_layers"] * conv,
        recurrent=stage["linear_layers"] * recurrent,
        mtp=mtp,
    )
    sizes["total"] = sum(sizes.values())
    return stage, sizes


def _memory(case, cfg, demand):
    """Estimate a heavily loaded rank, in GiB. Never divide rank memory by DP."""
    model, hw = case["model"], case["hardware"]
    d = model["structure"]
    size = _BYTES[model["dtype"]]
    tp, pp = cfg["tp"], cfg["pp"]
    stage, sizes = _cache(model, cfg)
    cache = sizes["total"] * (120 if cfg["prefix_cache"] else 110) / (100 * _GIB)
    # Planning factors, not measurements. Leave a replicated and a per-stage margin.
    tower = demand["tower"]
    weights = (model["parameter_count"] - tower) * size * 1.05 * (0.02 + 0.98 / (tp * pp)) / _GIB
    extra = {}
    if tower:
        extra["vision_weights_gib"] = tower * size * 1.05 / _GIB
        weights += extra["vision_weights_gib"]
    workspace = 12 * size * d["hidden_size"] * cfg["max_num_batched_tokens"] / _GIB
    if demand["visual"]:
        # Fixed cohorts run separately. A mixed trace may concentrate all
        # active visual requests on one replica, independent of DP balance.
        active = min(cfg["max_num_seqs"], cfg["concurrency"])
        peak_bytes = max(
            v["workspace_bytes"]
            * (active if case.get("traffic") is not None else min(w["batch"], active))
            for w, v in zip(case["workloads"], demand["visual"])
            if v
        )
        extra["vision_workspace_bytes"] = peak_bytes
        workspace += peak_bytes / _GIB
    if "speculation" in case:
        extra["draft_workspace_bytes"] = switch_speculation.workspace_bytes(case, cfg)
        workspace += extra["draft_workspace_bytes"] / _GIB
    peak = weights + cfg["kv_cache_gib"] + hw["runtime_gib"] + workspace + 2 * cfg["graph"]
    return dict(
        devices=tp * pp * cfg["dp"],
        weights_gib=weights,
        workspace_gib=workspace,
        kv_required_gib=cache,
        state_gib=(sizes["conv"] + sizes["recurrent"]) / _GIB,
        cache_bytes=sizes,
        cache_stage=stage,
        peak_gib=peak,
        headroom_gib=hw["hbm_gib"] - hw["reserve_gib"] - peak,
        **extra,
    )


def token_floor(case, cfg, longest_input):
    """Minimum for one prefill or a full decode tick. Fixed batches can need more."""
    prefill = cfg["prefill_chunk"] if case.get("chunked_prefill", True) else longest_input
    return max(prefill, cfg["max_num_seqs"] * (1 + cfg["mtp"]))


def _estimate(case, cfg, demand):
    hw, limits, model = case["hardware"], case["limits"], case["model"]
    replay = {}
    if "replay_floor_tokens" in demand:
        floor = demand["replay_floor_tokens"]
        replay = dict(
            replay_floor_tokens=floor, replay_headroom_tokens=cfg["max_num_batched_tokens"] - floor
        )
        if replay["replay_headroom_tokens"] < 0:
            return dict(replay, feasible=False, reason="replay_budget")
        if cfg["prefix_cache"] or cfg["mtp"]:
            return dict(
                feasible=False,
                reason="replay_native_cache" if cfg["prefix_cache"] else "replay_mtp",
            )
    d = model["structure"]
    tp, dp, pp = cfg["tp"], cfg["dp"], cfg["pp"]
    for key in _TOPOLOGY:
        if not limits.get("allow_" + key, True) and cfg[key] != case["baseline"][key]:
            return dict(feasible=False, reason="fixed_" + key)
    if (limits["dp1_only"] and dp != 1) or (limits["pp1_only"] and pp != 1):
        return dict(feasible=False, reason="plugin_topology")
    if tp * dp * pp > hw["devices"]:
        return dict(feasible=False, reason="devices")
    if hw["tp_group_size"] % tp or (pp > 1 and not hw["allow_pp"]):
        return dict(feasible=False, reason="links")
    if d["num_experts"] and (tp > 1 or pp > 1):
        return dict(feasible=False, reason="expert_placement")
    if any(d[key] % tp for key in ("hidden_size", "num_attention_heads", "num_key_value_heads")):
        return dict(feasible=False, reason="tp_sharding")
    if d["linear_layers"] and (d["linear_num_key_heads"] % tp or d["linear_num_value_heads"] % tp):
        return dict(feasible=False, reason="linear_sharding")
    if d["num_hidden_layers"] % pp:
        return dict(feasible=False, reason="pp_sharding")
    for key in (*_FLAGS, "mtp"):
        if cfg[key] and not limits["allow_" + key]:
            return dict(feasible=False, reason="disabled_" + key)
    if cfg["gdn"] and not d["linear_layers"]:
        return dict(feasible=False, reason="no_linear_attention")
    if cfg["mtp"] > switch_speculation.max_steps(case) or (cfg["mtp"] and pp > 1):
        return dict(feasible=False, reason="mtp_layout")
    batch, length = demand["batch"], demand["length"]
    if not length + cfg["mtp"] <= cfg["max_model_len"] <= model["max_position_embeddings"]:
        return dict(feasible=False, reason="context")
    if min(cfg["batch"] * dp, cfg["concurrency"]) < batch:
        return dict(feasible=False, reason="workload_batch")
    if cfg["batch"] > cfg["max_num_seqs"] or cfg["concurrency"] > dp * cfg["max_num_seqs"]:
        return dict(feasible=False, reason="scheduler_capacity")
    if cfg["max_num_batched_tokens"] < token_floor(case, cfg, demand["longest_input"]):
        return dict(feasible=False, reason="token_budget")
    info = _memory(case, cfg, demand)
    if info["kv_required_gib"] > cfg["kv_cache_gib"]:
        return dict(info, feasible=False, reason="kv_capacity")
    if info["headroom_gib"] < 0:
        return dict(info, feasible=False, reason="hbm")
    return dict(info, feasible=True, **replay)


def estimate(case, cfg):
    """Check one layout against the workload and resources, independent of search domains."""
    demand = _validate(case)
    _config(cfg)
    return _estimate(case, cfg, demand)


def _design(domains, base, size):
    # Local contrasts and rebalanced parallel layouts before global exploration.
    anchor = tuple(b if b in domain else domain[0] for b, domain in zip(base, domains))
    yield anchor
    for i, domain in enumerate(domains):
        for x in domain:
            yield anchor[:i] + (x,) + anchor[i + 1 :]
    for layout in product(*domains[:3]):
        yield layout + anchor[3:]
        ideal = (anchor[3] * anchor[1] + layout[1] - 1) // layout[1]
        batch = min(domains[3], key=lambda x: (x < ideal, abs(x - ideal)))
        yield layout + (batch,) + anchor[4:]
    # Mixed radix permutation with a coprime stride. Never materialize the product.
    stride = max(1, (math.isqrt(5 * size * size) - size) // 2)
    while math.gcd(size, stride) != 1:
        stride += 1
    for i in range(size):
        index, point = i * stride % size, []
        for domain in domains:
            index, digit = divmod(index, len(domain))
            point.append(domain[digit])
        yield tuple(point)


def _diverse(rows, cap, base):
    """Retain topology contrasts, then one-axis moves, then maximin Hamming points."""
    if len(rows) <= cap:
        return list(rows)
    selected, layouts = [], {base[:3]}
    distances = {r: sum(a != b for a, b in zip(r, base)) for r in rows}
    for r in sorted(rows, key=distances.get):
        if r[:3] not in layouts:
            selected.append(r)
            layouts.add(r[:3])
        if len(selected) == cap:
            return selected
    for r in rows:
        if distances[r] == 1 and r not in selected:
            selected.append(r)
        if len(selected) == cap:
            return selected
    cursor = 0
    while len(selected) < cap:
        while cursor < len(selected):
            point = selected[cursor]
            cursor += 1
            distances.pop(point)
            for r, old in distances.items():
                distances[r] = min(old, sum(a != b for a, b in zip(point, r)))
        selected.append(max(distances, key=distances.get))
    return selected


def enumerate_space(case, *, review=None):
    """Apply workload-specific constraints before capping the diverse shortlist."""
    demand = _validate(case)
    baseline = _estimate(case, case["baseline"], demand)
    if not baseline["feasible"]:
        raise ValueError("infeasible baseline: " + baseline["reason"])
    space = case.get("space")
    _check(isinstance(space, dict) and set(space) == set(AXES), "space axes")
    _integer(case.get("max_trials"), "max_trials", high=4096)
    _integer(case.get("max_candidates"), "max_candidates", high=128)
    domains = [space[key] for key in AXES]
    for key, values in zip(AXES, domains):
        _check(isinstance(values, list) and 1 <= len(values) <= 32, key)
        for x in values:
            _axis(key, x)
        _check(len(set(values)) == len(values), "duplicate " + key)
    base = tuple(case["baseline"][key] for key in AXES)
    if not case.get("chunked_prefill", True):
        # Collapse an inactive axis before trial counting and diversity scoring.
        # Keep a legal domain value even when the baseline lies outside it.
        i = AXES.index("prefill_chunk")
        value = base[i] if base[i] in domains[i] else min(domains[i])
        domains[i] = [value]
        base = base[:i] + (value,) + base[i + 1 :]
    audit = {}
    if "replay_floor_tokens" in demand:
        # A miss here is known before any capped sampling. Preserve the
        # original domain count and report analytic exclusions separately.
        original_size = math.prod(map(len, domains)) - int(
            all(x in d for x, d in zip(base, domains))
        )
        skipped = switch_hypic.reduce_domains(AXES, domains, demand["replay_floor_tokens"])
        audit["hypic_replay"] = dict(
            original_alternatives=original_size,
            pruned=skipped,
            required_tokens=demand["replay_tokens"],
            contract_sha256=demand["hypic_replay_sha256"],
        )
    size = math.prod(map(len, domains))
    alternatives = size - int(all(x in d for x, d in zip(base, domains)))
    seen, valid, rejected = set(), {}, Counter()
    for row in _design(domains, base, size) if alternatives else ():
        if len(seen) >= min(alternatives, case["max_trials"]):
            break
        if row == base or row in seen:
            continue
        seen.add(row)
        cfg = dict(zip(AXES, row))
        info = _estimate(case, cfg, demand)
        if info["feasible"] and review is not None:
            info = review(cfg, info)
        if info["feasible"]:
            valid[row] = info
        else:
            rejected[info["reason"]] += 1
    selected = _diverse(valid, case["max_candidates"], base)
    return dict(
        candidates=[dict(zip(AXES, row)) for row in selected],
        estimates=[valid[row] for row in selected],
        baseline_estimate=baseline,
        **audit,
        **({"visual_workloads": demand["visual"]} if demand["visual"] else {}),
        space_size=alternatives,
        evaluated=len(seen),
        rejected=dict(rejected),
        accepted_before_limit=len(valid),
        truncated=len(seen) < alternatives,
        deployment_permitted=False,
    )
