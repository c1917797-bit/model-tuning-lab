"""CPU-only Qwen3 to Qwen3Next transition with observed, reversible norm dispatch."""

from collections import Counter
import hashlib
import inspect
import sys
from pathlib import Path

import switch_codegen as codegen
import switch_gated_norm as norm
import switch_graph as graph
import switch_patch as patch
import switch_upstream as upstream
from switch_adaptation import _load
from switch_qwen_cpu import _write, _paths, _embedded
from switch_space import estimate
from switch_state_trace import difference
from switch_trial import digest, require, script_id


def target(root, base):
    import torch
    from transformers.models.qwen3_next.modeling_qwen3_next import (
        Qwen3NextConfig,
        Qwen3NextForCausalLM,
    )

    cfg = Qwen3NextConfig(
        vocab_size=base.vocab_size,
        hidden_size=base.hidden_size,
        intermediate_size=base.intermediate_size,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        attn_implementation="eager",
        use_cache=True,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=24,
        decoder_sparse_step=1,
        mlp_only_layers=[0],
        layer_types=["linear_attention", "full_attention", "linear_attention"],
    )
    source = Path(inspect.getsourcefile(Qwen3NextForCausalLM)).read_bytes()
    require(
        hashlib.sha256(source).hexdigest() == norm.SOURCE, "different installed Qwen3Next revision"
    )
    with (root / upstream.FILENAME).open("xb") as f:
        f.write(source)
    with torch.device("cpu"):
        return cfg, Qwen3NextForCausalLM(cfg).eval()


def catalog(root, pair):
    costs = dict.fromkeys(upstream.ROLES, 1)
    _write(root / "costs.json", costs)
    proposal = upstream.draft(
        root / "source", root / "target", root / upstream.FILENAME, costs, pins=pair
    )
    _write(root / "draft.json", proposal)
    # This fixture has a known interface map and constructed costs. The general
    # upstream command never produces a reviewed catalog or an adoption record.
    return dict(
        proposal, reviewed=True, evidence="Synthetic CPU fixture only. Equal illustrative costs."
    )


def _cache_bytes(case, model):
    """Compare actual logical storage to the planner on exactly one full 16-token block."""
    import torch
    from switch_state_capture import _cached

    predicted = estimate(case, dict(case["baseline"], max_model_len=16))["cache_bytes"]
    with torch.inference_mode():
        out = _paths(model, torch.arange(16, dtype=torch.long, device="cpu").reshape(1, -1), None)
    actual = dict(kv=0, recurrent=0, conv=0, mtp=0)
    for i, kind in enumerate(case["model"]["layer_types"]):
        for key, t in _cached(out.past_key_values, i, kind).items():
            actual["kv" if key in ("key", "value") else key] += t.numel() * t.element_size()
    actual["total"] = sum(actual.values())
    require(actual == predicted, "logical hybrid cache differs from planning model")
    return actual


def norm_catalog(root, shape):
    return dict(
        class_name=norm.OWNER,
        inputs=dict(hidden_states=shape, gate=shape),
        dtype="float32",
        source_sha256=norm.SOURCE,
        config_sha256=graph._read(root / "target" / "config.json")[1],
        reviewed=True,
        cost_unit="hours",
        evidence="Explicit CPU-only missing-operator exercise",
        options=dict(
            norm=dict(
                implementation=norm.KIND, mode="new", pattern=graph.gated_norm_pattern(), cost=1
            )
        ),
        interactions=[],
    )


def _tasks(root, shapes):
    tasks = {}
    for shape in shapes:
        row = graph.analyze(
            root / upstream.FILENAME,
            norm_catalog(root, shape),
            config_path=root / "target" / "config.json",
        )
        require(
            row["plan"] and len(row["gaps"]) == len(row["generation_tasks"]) == 1,
            "unexpected norm coverage",
        )
        task = row["generation_tasks"][0]
        require(task["kind"] == norm.KIND and task["shape"] == shape, "wrong operator generated")
        tasks["x".join(map(str, shape))] = task
    return tasks


def _binding(tasks):
    require(set(tasks) == {"20x128", "4x128"}, "need matching prefill and decode tasks")
    return dict(
        module=norm.MODULE,
        owner=norm.OWNER,
        entry="forward",
        source_sha256=norm.SOURCE,
        task=tasks["20x128"],
        decode_task=tasks["4x128"],
        backend="cpu",
        reviewed=True,
        review_sha256=digest(["synthetic local dispatch fixture only", tasks]),
    )


def _operator(root, model, tokens, work, shapes):
    """One explicit CPU gap exercise, independent from the upstream receipt."""
    import torch
    from switch_state_capture import _cached, _round, weights

    tasks = _tasks(root, shapes)
    paths = []
    for key, task in tasks.items():
        path = root / ("op-" + key)
        codegen.generate(task, path)
        paths.append(path)
    gold = _load(root, "native.trace.json")["runs"][0]["steps"]
    spec = work["state_probe"]
    traces = {}
    runs = set()
    for arm in ("disabled", "enabled", "restored"):
        with (
            patch.applied_norm(model, paths, enabled=arm == "enabled") as op,
            torch.inference_mode(),
        ):
            probe = _round(model, list(model.model.layers), tokens, spec, _paths, _cached)
        require(probe["run_id"] not in runs and op.restored, "reused probe or failed restoration")
        runs.add(probe["run_id"])
        require(weights(model) == spec["weights_sha256"], "parameter drift after " + arm)
        mismatch = difference(gold, probe["steps"])
        if mismatch or digest(gold) != digest(probe["steps"]):
            _write(root / "first-operator-difference.json", dict(arm=arm, first=mismatch))
            raise ValueError(f"{arm} differs from native at {mismatch}")
        traces[arm] = dict(steps=probe["steps"], stats=op.stats, hits=op.hits, restored=op.restored)
    _write(root / "operator-states.json", traces)
    binding = _binding(tasks)
    built = patch.build(
        root / "op-20x128", root / "delivery", binding=binding, decode_dir=root / "op-4x128"
    )
    require(
        built["activated"]
        and built["rollback"]
        and not built["npu_candidate"]
        and built["probes"]["enabled"]["hits"] == dict.fromkeys(tasks, 1),
        "dual-shape patch not activated and restored",
    )
    _write(root / "binding.json", binding)
    _write(root / "processes.json", built["probes"])
    return _verify_operator(root, work, shapes)


def _verify_operator(root, work, shapes):
    tasks = _tasks(root, shapes)
    spec = work["state_probe"]
    gold = _load(root, "native.trace.json")["runs"][0]["steps"]
    traces = _load(root, "operator-states.json")
    require(set(traces) == {"disabled", "enabled", "restored"}, "incomplete activation controls")
    counts = Counter()
    for n in [spec["prompt_tokens"]] + [1] * spec["decode_steps"]:
        counts[str(4 * n) + "x128"] += spec["layer_types"].count("linear_attention")
    require(set(tasks) == set(counts), "uncovered prefill or decode")
    packages = {}
    for key, task in tasks.items():
        content = codegen._checked(root / ("op-" + key))
        require(content == norm.render(task), "generated code differs from selected graph")
        packages[key] = hashlib.sha256(content["manifest.json"]).hexdigest()
    for arm, row in traces.items():
        expected = dict(
            steps=gold,
            stats=dict(cpu=sum(counts.values()) if arm == "enabled" else 0, npu=0, fallback=0),
            hits=dict(counts) if arm == "enabled" else {},
            restored=True,
        )
        require(digest(row) == digest(expected), "operator states, activation or rollback differ")
    binding = _binding(tasks)
    require(binding == _load(root, "binding.json"), "unexpected norm binding")
    # Validate saved bytes without running anything from an archived package.
    rendered = patch._render(binding)
    folder = root / "delivery"
    package = folder / patch.NORM_NAME
    patch._compare(package, rendered)
    archive = patch._zip(rendered)
    require(patch._read(folder / (patch.NORM_NAME + ".zip")) == archive, "changed CPU delivery")
    for key, prefix in (("20x128", "operator"), ("4x128", "decode_operator")):
        require(
            hashlib.sha256(rendered[prefix + "/manifest.json"]).hexdigest() == packages[key],
            "package and model dispatch differ",
        )
    processes = _load(root, "processes.json")
    require(
        set(processes) == {"disabled", "enabled", "uninstalled"}
        and len({p["reference_sha256"] for p in processes.values()}) == 1,
        "missing activation control",
    )
    for mode, p in processes.items():
        active = mode == "enabled"
        require(
            type(p["pid"]) is int
            and p["pid"] > 0
            and p["activated"] is active
            and p["rollback"] is active
            and (active or "hits" not in p)
            and p["max_error"] == 0
            and [event["event"] for event in p["events"]]
            == (
                ["MST_GATE_ACTIVE", "MST_GATE_HOT", "MST_GATE_FALLBACK", "MST_GATE_ROLLBACK"]
                if active
                else []
            ),
            "unexpected independent process result",
        )
        if active:
            require(
                digest(p["hits"]) == digest(dict.fromkeys(tasks, 1))
                and all(
                    e["pid"] == p["pid"]
                    and e.get("role") == "cpu-worker"
                    and e["manifest_sha256"]
                    == hashlib.sha256(rendered["MANIFEST.json"]).hexdigest()
                    and e["patch_sha256"] == hashlib.sha256(rendered["patch.py"]).hexdigest()
                    and e["source_sha256"] == norm.SOURCE
                    for e in p["events"]
                ),
                "wrong patch identity",
            )
            # The independent probe runs a supported call and a deliberately
            # wrong-rank call per shape. Only the first hit and fallback emit.
            counts_at_event = [(0, 0), (1, 0), (1, 1), (2, 2)]
            for event, (cpu, fallback) in zip(p["events"], counts_at_event):
                expected_hits = {"20x128": int(cpu > 0), "4x128": int(cpu == 2)}
                require(
                    digest(event.get("hits")) == digest(expected_hits)
                    and digest(event.get("stats"))
                    == digest(dict(cpu=cpu, npu=0, fallback=fallback)),
                    "independent process hit or rollback counters differ",
                )
    return dict(
        packages=packages,
        archive_sha256=hashlib.sha256(archive).hexdigest(),
        process_reference_sha256=processes["enabled"]["reference_sha256"],
        states_sha256=digest(traces),
        hits=dict(counts),
        fallback=0,
        rollback=True,
        scope="explicit_cpu_gap_only",
        npu_candidate=False,
    )


def verify_model(root, case, model, tokens, work, *, operator_probe):
    from switch_state_capture import capture
    from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextDynamicCache

    require(case["synthetic"] is True and work["resumable"], "CPU fixture required")
    bindings = upstream.bindings(work)
    _write(root / "bindings.json", bindings)
    runtime = digest(
        [
            case["model"]["framework"],
            bindings,
            [
                script_id(n + ".py")
                for n in ("switch_qwen_cpu", "switch_upstream", "switch_hybrid_cpu")
            ],
        ]
    )
    counts = Counter()
    shapes = Counter()
    paths = dict(model.named_modules())
    names = {m: n for n, m in paths.items()}
    by_path = Counter()
    updates = []

    def trace_update(frame, event, arg):
        if event == "call" and frame.f_code is Qwen3NextDynamicCache.update.__code__:
            updates.append(frame.f_locals["layer_idx"])

    def observe(module, args, output):
        name = type(module).__name__
        counts[name] += 1
        by_path[names[module]] += 1
        if name == norm.OWNER:
            require(
                len(args) == 2
                and args[0].shape == args[1].shape
                and args[0].ndim == 2
                and str(args[0].dtype) == str(args[1].dtype) == "torch.float32",
                "unexpected gate inputs",
            )
            shapes[tuple(args[0].shape)] += 1

    owners = {item[0].split(".")[0] for item in upstream.ROLES.values()} | {
        norm.OWNER,
        "Qwen3NextMLP",
    }
    handles = []
    require(sys.getprofile() is None, "run the standalone CPU probe without another profiler")
    try:
        for module in model.modules():
            if type(module).__name__ in owners:
                handles.append(module.register_forward_hook(observe))
        sys.setprofile(trace_update)
        capture(
            root,
            case,
            work,
            model,
            tokens,
            native=_paths,
            adapted=_embedded,
            runtime_sha256=runtime,
            author="offline-example",
        )
    finally:
        sys.setprofile(None)
        for handle in handles:
            handle.remove()
    observed = [list(shape) for shape in sorted(shapes)]
    details = dict(
        scope="offline",
        calls=dict(counts),
        calls_by_path=dict(by_path),
        cache_updates=updates,
        shapes=observed,
        norm_calls=[shapes[tuple(k)] for k in observed],
        cache_bytes=_cache_bytes(case, model),
        operator=_operator(root, model, tokens, work, observed) if operator_probe else None,
    )
    _write(root / "hybrid.json", details)


def audit_hybrid(root, case, work):
    require(case["synthetic"] is True, "only a seeded CPU case")
    draft = upstream.draft(
        root / "source",
        root / "target",
        root / upstream.FILENAME,
        _load(root, "costs.json"),
        pins=case["checkpoints"],
    )
    require(
        digest(draft) == digest(_load(root, "draft.json")) and not draft["reviewed"],
        "changed draft",
    )
    spec = work["state_probe"]
    raw = _load(root, "hybrid.json")
    calls = raw["calls"]
    steps = 2 * spec["repeats"] * (1 + spec["decode_steps"])
    for name, value in (
        ("ForCausalLM", steps),
        ("DecoderLayer", 3 * steps),
        ("Attention", steps),
        ("GatedDeltaNet", 2 * steps),
        ("RMSNormGated", 2 * steps),
        ("SparseMoeBlock", 2 * steps),
    ):
        require(calls.get("Qwen3Next" + name) == value, "missing upstream activation " + name)
    require(calls.get("Qwen3NextMLP", 0) >= steps, "missing dense or shared expert path")
    require(raw["cache_updates"] == [1] * steps, "missing KV update in the full attention layer")
    by_path = raw["calls_by_path"]
    for i, kind in enumerate(spec["layer_types"]):
        base = f"model.layers.{i}"
        attn = base + (".linear_attn" if kind == "linear_attention" else ".self_attn")
        require(
            by_path.get(base) == by_path.get(base + ".mlp") == by_path.get(attn) == steps,
            "missing layer, FFN or attention path",
        )
        if kind == "linear_attention":
            require(by_path.get(attn + ".norm") == steps, "missing gated norm activation")
        if i != 0:
            require(
                by_path.get(base + ".mlp.shared_expert") == steps
                and any(
                    name.startswith(base + ".mlp.experts.") and count > 0
                    for name, count in by_path.items()
                ),
                "missing shared or routed expert",
            )
    require(
        raw["scope"] == "offline"
        and raw["shapes"] == [[4, 128], [20, 128]]
        and raw["norm_calls"]
        == [2 * spec["repeats"] * spec["decode_steps"] * 2, 2 * spec["repeats"] * 2]
        and raw["cache_bytes"]
        == estimate(case, dict(case["baseline"], max_model_len=16))["cache_bytes"],
        "changed hybrid evidence",
    )
    if raw["operator"] is not None:
        require(
            raw["operator"] == _verify_operator(root, work, raw["shapes"]),
            "changed operator report",
        )
    else:
        require(
            not any(
                (root / name).exists()
                for name in ("operator-states.json", "binding.json", "delivery", "processes.json")
            )
            and not list(root.glob("op-*")),
            "unexpected operator artifacts",
        )
    return raw
