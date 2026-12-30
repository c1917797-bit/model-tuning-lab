"""Audit logical target-model states. This module never imports a runtime or reads tensor bytes."""

from switch_trial import digest, require, script_id
from validate_monkeypatch_package import digest as sha

PAGED_SCHEMA = "switch-ascend-paged-trace/v1"


def freeze(case, layout):
    p = case["state_probe"]
    dims = case["model"]["structure"]
    require(
        isinstance(p, dict)
        and set(p)
        == {
            "input_sha256",
            "weights_sha256",
            "prompt_tokens",
            "decode_steps",
            "repeats",
            "vocab_size",
        },
        "missing deterministic probe contract",
    )
    for field, low, high in (
        ("prompt_tokens", 1, 512),
        ("decode_steps", 1, 16),
        ("repeats", 2, 5),
        ("vocab_size", 2, 2**24),
    ):
        require(type(p[field]) is int and low <= p[field] <= high, "invalid " + field)
    sha(p["input_sha256"], "input")
    sha(p["weights_sha256"], "state dictionary")
    require(
        isinstance(layout, list)
        and layout == case["model"].get("layer_types", layout)
        and len(layout) == dims["num_hidden_layers"]
        and layout.count("linear_attention") == dims["linear_layers"]
        and layout.count("full_attention") == dims["full_layers"]
        and p["prompt_tokens"] + p["decode_steps"] <= case["baseline"]["max_model_len"]
        and p["repeats"] * (1 + p["decode_steps"]) * len(layout) <= 12000,
        "incompatible layout or oversized probe",
    )
    return dict(p, layer_types=layout)


def _tensor(row, shape, dtypes, label):
    require(
        isinstance(row, dict)
        and set(row) == {"dtype", "shape", "sha256"}
        and isinstance(row["dtype"], str)
        and row["dtype"] in dtypes
        and digest(row["shape"]) == digest(shape),
        "wrong shape or dtype for " + label,
    )
    sha(row["sha256"], label)


def cache_digest(layers):
    return digest([{k: v for k, v in layer.items() if k != "hidden"} for layer in layers])


def _step(row, i, case, spec, previous, *, paged=False):
    require(
        isinstance(row, dict)
        and set(row) == {"input_sha256", "token_sha256", "logits", "layers", "cache_before_sha256"}
        and row["input_sha256"]
        == (spec["input_sha256"] if previous is None else previous["token_sha256"])
        and row["cache_before_sha256"]
        == (None if previous is None else cache_digest(previous["layers"])),
        "changed prompt, generated token or cache handoff",
    )
    sha(row["token_sha256"], "generated token")
    dtype = case["model"]["dtype"]
    _tensor(row["logits"], [1, spec["vocab_size"]], (dtype, "FP32"), "last logits")
    seq = spec["prompt_tokens"] + i
    d = case["model"]["structure"]
    require(
        isinstance(row["layers"], list) and len(row["layers"]) == len(spec["layer_types"]),
        "incomplete probe states",
    )
    for idx, (layer, kind) in enumerate(zip(row["layers"], spec["layer_types"])):
        label = f"step {i} layer {idx} "
        require(isinstance(layer, dict), label + "invalid layer")
        _tensor(
            layer.get("hidden"),
            [1, seq if i == 0 else 1, d["hidden_size"]],
            (dtype,),
            label + "hidden",
        )
        if kind == "full_attention":
            require(set(layer) == {"hidden", "key", "value"}, label + "missing logical K/V")
            for key in ("key", "value"):
                _tensor(
                    layer[key],
                    [1, d["num_key_value_heads"], seq, d["head_dim"]],
                    (dtype,),
                    label + key,
                )
        else:
            require(set(layer) == {"hidden", "conv", "recurrent"}, label + "missing linear state")
            v = d["linear_num_value_heads"]
            kd, vd = d["linear_key_head_dim"], d["linear_value_head_dim"]
            width = 2 * d["linear_num_key_heads"] * kd + v * vd
            # V1 stores only the causal history with speculation disabled. The offline
            # reference records a full kernel. Never pad or silently accept either length.
            history = d["linear_conv_kernel_dim"] - int(paged)
            require(history > 0, "missing causal history")
            _tensor(layer["conv"], [1, width, history], (dtype,), label + "conv")
            _tensor(layer["recurrent"], [1, v, kd, vd], (dtype, "FP32"), label + "recurrent")


def difference(left, right):
    """Report only the first differing role. Do not retain tokens or tensor values."""
    for i, (a, b) in enumerate(zip(left, right)):
        for idx, (x, y) in enumerate(zip(a["layers"], b["layers"])):
            for role in ("hidden", "key", "value", "conv", "recurrent"):
                if x.get(role) != y.get(role):
                    return dict(step=i, layer=idx, role=role)
        for key in ("logits", "token_sha256", "input_sha256", "cache_before_sha256"):
            if a[key] != b[key]:
                return dict(step=i, layer=None, role=key)
    return None


def check_ranks(observation, traces, case):
    """Replay the paired observer releases against the exact per-arm trace hashes."""
    spec, tp = case["state_probe"], case["baseline"]["tp"]
    n = spec["repeats"]
    ticket = sha(observation["ticket_sha256"], "service ticket")
    exits = observation["exits"]
    require(len(exits) == 2 * n and len(traces) == 2 and tp > 1, "incomplete TP observations")
    seen = set()

    def unique(pin):
        require(sha(pin, "observation") not in seen, "reused service or TP process observation")
        seen.add(pin)

    for arm, trace in enumerate(traces):
        records = exits[arm * n : (arm + 1) * n]
        require(
            trace["rank_proof_sha256"] == digest([ticket, records]) and len(trace["runs"]) == n,
            "changed TP observation or order",
        )
        for item, run in zip(records, trace["runs"]):
            for key in ("permit_sha256", "activation_sha256", "release_sha256"):
                unique(item[key])
            data = item["observation"]
            rows = data["ranks"]
            unique(data["job_sha256"])
            require(
                item["run_sha256"] == digest(run)
                and data["scope"] == "device_capture"
                and data["released"] is True
                and data["complete"] is True
                and len(rows) == len(data["workers"]) == tp
                and run["run_id"] == data["run_id"] == digest([r["run_id"] for r in rows]),
                "missing TP run or process",
            )
            unique(rows[0]["request_sha256"])
            worker = sha(rows[0]["worker_sha256"], "observer")
            steps = digest(run["steps"])
            frames = (2 * spec["decode_steps"] + 1) * case["model"]["structure"][
                "num_hidden_layers"
            ]
            require(
                [r["rank"] for r in rows] == list(range(tp))
                and {r["device"] for r in rows} == {f"npu:{i}" for i in range(tp)},
                "missing TP process or device",
            )
            for state, r in zip(data["workers"], rows):
                unique(state)
                unique(r["run_id"])
                sha(r["mapping_sha256"], "cache mapping")
                require(
                    r["scope"] == "device_capture"
                    and r["released"] is True
                    and r["complete"] is True
                    and r["frames"] == frames
                    and r["state_sha256"] == state
                    and r["steps_sha256"] == steps
                    and r["request_sha256"] == rows[0]["request_sha256"]
                    and r["worker_sha256"] == worker,
                    "inconsistent TP release",
                )


def summarize(trace, work, case, arm, binding, seen):
    """Reconstruct the only acceptable short probe from privately held per-step evidence."""
    spec = work["state_probe"]
    require(
        spec == freeze(case, spec["layer_types"]) and work["case_sha256"] == digest(case),
        "different state contract",
    )
    keys = {
        "schema",
        "scope",
        "arm",
        "request_sha256",
        "runtime_sha256",
        "input_sha256",
        "weights_sha256",
        "runs",
        "producer_sha256",
    }
    if arm == "adapted":
        keys.add("binding_sha256")
        require(trace.get("binding_sha256") == binding, "wrong active implementation")
    paged = trace.get("schema") == PAGED_SCHEMA
    if paged:
        keys.add("rank_proof_sha256")
        sha(trace.get("rank_proof_sha256"), "rank proof")
    require(
        set(trace) == keys
        and (
            trace["schema"] == "switch-state-trace/v1"
            or (
                paged
                and trace["scope"] == "service"
                and type(case["baseline"]["tp"]) is int
                and case["baseline"]["tp"] > 1
                and all(case["baseline"][key] == 0 for key in ("mtp", "graph", "prefix_cache"))
                and case["baseline"]["pp"] == case["baseline"]["dp"] == 1
            )
        )
        and trace["arm"] == arm
        and trace["request_sha256"] == digest(work)
        and trace["scope"] in ("offline", "service")
        and trace["weights_sha256"] == spec["weights_sha256"]
        and trace["input_sha256"] == spec["input_sha256"],
        "changed trace identity",
    )
    sha(trace["runtime_sha256"], "runtime")
    sha(trace["producer_sha256"], "producer")
    if trace["scope"] == "service":
        require(
            trace["producer_sha256"] != script_id("switch_state_capture.py"),
            "offline producer cannot certify service",
        )
    runs = trace["runs"]
    require(isinstance(runs, list) and len(runs) == spec["repeats"], "wrong repeat count")
    for num, run in enumerate(runs):
        require(
            isinstance(run, dict)
            and set(run) == {"run_id", "steps"}
            and isinstance(run["steps"], list)
            and len(run["steps"]) == 1 + spec["decode_steps"],
            "incomplete decode sequence",
        )
        identity = sha(run["run_id"], "run id")
        require(identity not in seen, "reused probe invocation")
        seen.add(identity)
        prev = None
        for i, row in enumerate(run["steps"]):
            _step(row, i, case, spec, prev, paged=paged)
            prev = row
        if num:
            change = difference(runs[0]["steps"], run["steps"])
            require(not change, f"non-deterministic {arm} run {num} at {change}")
    steps = runs[0]["steps"]
    stages = {}
    for phase, rows in (("prefill", steps[:1]), ("decode", steps[1:])):
        stages[phase] = dict(
            layers=[
                digest([phase, j, kind, [s["layers"][j] for s in rows]])
                for j, kind in enumerate(spec["layer_types"])
            ],
            output_sha256=digest(
                [phase, "output", [[s["logits"], s["token_sha256"]] for s in rows]]
            ),
        )
    return dict(
        arm=arm,
        scope=trace["scope"],
        request_sha256=digest(work),
        runtime_sha256=trace["runtime_sha256"],
        input_sha256=spec["input_sha256"],
        run_sha256=digest(trace),
        stages=stages,
        **({"binding_sha256": binding} if arm == "adapted" else {}),
    )
