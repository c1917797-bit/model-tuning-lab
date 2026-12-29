"""Bounded joint topology and scheduler design. No runtime or device discovery."""

from collections import Counter
from itertools import product
import math
import re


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
    _check(dims["num_attention_heads"] % dims["num_key_value_heads"] == 0, "GQA")
    _check(not dims["num_experts"], "MoE needs an expert placement model")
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
    for w in loads:
        _check(isinstance(w, dict) and set(w) == {*dimensions, "weight"}, "workload fields")
        for key in dimensions:
            _integer(w[key], key)
        _positive(w["weight"], "weight")
        row = tuple(w[key] for key in dimensions)
        _check(row not in seen, "duplicate workload")
        seen.add(row)
    _config(case.get("baseline"))
    return max(w["batch"] for w in loads), max(
        w["input_tokens"] + w["output_tokens"] for w in loads
    )


def _memory(model, hw, cfg):
    """Estimate a heavily loaded rank, in GiB. Never divide rank memory by DP."""
    d = model["structure"]
    size = _BYTES[model["dtype"]]
    tp, pp, mtp = cfg["tp"], cfg["pp"], cfg["mtp"]
    seqs = cfg["max_num_seqs"]
    stage = d["num_hidden_layers"] // pp
    # Bound full and linear layers independently when the PP cut points are unknown.
    full, linear = min(stage, d["full_layers"]), min(stage, d["linear_layers"])
    tokens = seqs * ((cfg["max_model_len"] + 15) // 16 * 16)
    kv = 2 * tokens * (full + mtp) * d["head_dim"] * (d["num_key_value_heads"] // tp) * size
    state = 0
    if linear:
        v = d["linear_num_value_heads"] // tp
        k = d["linear_num_key_heads"] // tp
        dk, dv = d["linear_key_head_dim"], d["linear_value_head_dim"]
        conv = d["linear_conv_kernel_dim"] * (2 * k * dk + v * dv) * size
        state = linear * seqs * (1 + mtp) * (4 * v * dk * dv + conv)
    cache = (kv + state) * (1.20 if cfg["prefix_cache"] else 1.10) / _GIB
    # Planning factors, not measurements. Leave a replicated and a per-stage margin.
    weights = model["parameter_count"] * size * 1.05 * (0.02 + 0.98 / (tp * pp)) / _GIB
    workspace = 12 * size * d["hidden_size"] * cfg["max_num_batched_tokens"] / _GIB
    peak = weights + cfg["kv_cache_gib"] + hw["runtime_gib"] + workspace + 2 * cfg["graph"]
    return dict(
        devices=tp * pp * cfg["dp"],
        weights_gib=weights,
        workspace_gib=workspace,
        kv_required_gib=cache,
        state_gib=state / _GIB,
        peak_gib=peak,
        headroom_gib=hw["hbm_gib"] - hw["reserve_gib"] - peak,
    )


def _estimate(case, cfg, demand):
    hw, limits, model = case["hardware"], case["limits"], case["model"]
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
    if cfg["mtp"] > d["mtp_layers"] or (cfg["mtp"] and pp > 1):
        return dict(feasible=False, reason="mtp_layout")
    batch, length = demand
    if not length + cfg["mtp"] <= cfg["max_model_len"] <= model["max_position_embeddings"]:
        return dict(feasible=False, reason="context")
    if min(cfg["batch"] * dp, cfg["concurrency"]) < batch:
        return dict(feasible=False, reason="workload_batch")
    if cfg["batch"] > cfg["max_num_seqs"] or cfg["concurrency"] > dp * cfg["max_num_seqs"]:
        return dict(feasible=False, reason="scheduler_capacity")
    if cfg["max_num_batched_tokens"] < max(
        cfg["prefill_chunk"], cfg["max_num_seqs"] * (1 + cfg["mtp"])
    ):
        return dict(feasible=False, reason="token_budget")
    info = _memory(model, hw, cfg)
    if info["kv_required_gib"] > cfg["kv_cache_gib"]:
        return dict(info, feasible=False, reason="kv_capacity")
    if info["headroom_gib"] < 0:
        return dict(info, feasible=False, reason="hbm")
    return dict(info, feasible=True)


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


def enumerate_space(case):
    """Return bounded alternatives, aligned rank estimates and first-failure counts."""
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
    size = math.prod(map(len, domains))
    alternatives = size - int(all(x in d for x, d in zip(base, domains)))
    seen, valid, rejected = set(), {}, Counter()
    for row in _design(domains, base, size):
        if len(seen) >= min(alternatives, case["max_trials"]):
            break
        if row == base or row in seen:
            continue
        seen.add(row)
        info = _estimate(case, dict(zip(AXES, row)), demand)
        if info["feasible"]:
            valid[row] = info
        else:
            rejected[info["reason"]] += 1
    selected = _diverse(valid, case["max_candidates"], base)
    return dict(
        candidates=[dict(zip(AXES, row)) for row in selected],
        estimates=[valid[row] for row in selected],
        baseline_estimate=baseline,
        space_size=alternatives,
        evaluated=len(seen),
        rejected=dict(rejected),
        accepted_before_limit=len(valid),
        truncated=len(seen) < alternatives,
        deployment_permitted=False,
    )
