"""Paired CPU-only diagnostic for the audited tiny Qwen3Next operator exercise."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import statistics
import tempfile
from time import perf_counter_ns
from types import SimpleNamespace

from switch_adaptation import _load
from switch_qwen_cpu import _paths, _write, audit
from switch_trial import digest, require, script_id

PROMPT = [7, 99, 51, 6, 12]
ARMS = ("native", "patched")
GATES = ("native", "patched", "restored")
ROUNDS = {"timing": 6, "profile": 2}
HITS = {"20x128": 2, "4x128": 6}


def _source(root):
    report = audit(root)
    require(digest(report) == digest(_load(root, "cpu-report.json")), "probe audit differs")
    spec = _load(root, "integration-request.json")["state_probe"]
    gold = _load(root, "native.trace.json")["runs"][0]["steps"]
    op = report.get("hybrid", {}).get("operator")
    case = _load(root, "case.json")
    require(
        report["scope"] == "offline"
        and case["synthetic"] is True
        and report["model"] == "tiny-random-qwen3-next-cpu"
        and report["layers"] == 3
        and report["shards"] == 2
        and report["parameters"] == 141376
        and spec["input_sha256"] == digest(PROMPT)
        and spec["decode_steps"] == 3
        and len(gold) == 4
        and spec["weights_sha256"] == report["checkpoint"]["weights_sha256"]
        and op
        and op["hits"] == HITS
        and op["rollback"]
        and not op["npu_candidate"],
        "expected the complete tiny CPU --hybrid --operator-probe fixture",
    )
    protocol = dict(
        schema="switch-hybrid-study/v1",
        scope="offline",
        synthetic=True,
        device="cpu",
        dtype="FP32",
        threads=1,
        batch=1,
        prompt_tokens=5,
        output_tokens=4,
        clock="perf_counter_ns",
        warmups_per_arm=1,
        rounds=ROUNDS,
        framework=case["model"]["framework"],
        probe_sha256=digest(report),
        weights_sha256=spec["weights_sha256"],
        operator_sha256=op["archive_sha256"],
        input_sha256=digest(PROMPT),
        reference_sha256=digest(gold),
        scripts={
            s: script_id(s + ".py")
            for s in (
                "switch_hybrid_study",
                "switch_qwen_cpu",
                "switch_hybrid_cpu",
                "switch_state_capture",
                "switch_patch",
                "switch_norm_runtime",
                "switch_codegen",
            )
        },
    )
    return protocol, spec, gold


def _model(root, protocol):
    import torch
    import transformers
    from safetensors.torch import load_file
    from switch_hybrid_cpu import target
    from switch_state_capture import weights
    from transformers.models.qwen3_next import modeling_qwen3_next as backend

    require(
        protocol["framework"]
        == f"transformers={transformers.__version__}|torch={torch.__version__}",
        "different framework",
    )
    require(
        all(
            getattr(backend, k) is None
            for k in (
                "FusedRMSNormGated",
                "causal_conv1d_fn",
                "causal_conv1d_update",
                "chunk_gated_delta_rule",
                "fused_recurrent_gated_delta_rule",
            )
        ),
        "this study requires the upstream CPU fallback",
    )
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    require(
        torch.get_num_threads() == torch.get_num_interop_threads() == 1,
        "single-thread CPU required",
    )
    with tempfile.TemporaryDirectory() as tmp:
        cfg, model = target(
            Path(tmp), SimpleNamespace(vocab_size=128, hidden_size=32, intermediate_size=64)
        )
    folder = root / "target"
    expected = dict(cfg.to_dict(), transformers_version=transformers.__version__, dtype="float32")
    require(
        digest(_load(folder, "config.json")) == digest(expected), "different tiny target config"
    )
    stored = {}
    for i in (1, 2):
        path = folder / f"model-{i:05d}-of-00002.safetensors"
        require(
            path.is_file() and not path.is_symlink() and path.stat().st_size <= 2**20,
            "invalid tiny shard",
        )
        shard = load_file(str(path), device="cpu")
        require(
            not stored.keys() & shard.keys()
            and all(t.dtype == torch.float32 and t.device.type == "cpu" for t in shard.values()),
            "expected distinct CPU FP32 weights",
        )
        stored.update(shard)
    model.load_state_dict(stored, strict=True)
    require(weights(model) == protocol["weights_sha256"], "different CPU state dict")
    return model.eval()


def _layout(seq):
    hidden = [1, seq, 32]
    layout = {"model.norm": ("norm", hidden)}
    for i in range(3):
        prefix = f"model.layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            layout[prefix + norm] = ("norm", hidden)
        layout[prefix + "mlp"] = ("ffn" if i == 0 else "moe", hidden)
        if i == 1:
            layout[prefix + "self_attn"] = ("attention", hidden)
            for name, heads in (("q", 4), ("k", 2)):
                layout[prefix + "self_attn." + name + "_norm"] = ("norm", [1, seq, heads, 8])
        else:
            layout[prefix + "linear_attn"] = ("gdn", hidden)
            layout[prefix + "linear_attn.norm"] = ("gated_norm", [4 * seq, 128])
    return layout


@contextmanager
def _hooks(model, events):
    """Only profile named boundaries. Do not separately charge experts inside MoE."""
    handles = []
    modules = dict(model.named_modules())
    active = {}

    def begin(module, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        row = dict(name=names[module], shape=list(x.shape))
        active[module] = row
        events.append(row)
        row["start_ns"] = perf_counter_ns()

    def end(module, args, out):
        stop = perf_counter_ns()
        active.pop(module)["end_ns"] = stop

    names = {modules[name]: name for name in _layout(1)}
    try:
        for module in names:
            handles.append(module.register_forward_pre_hook(begin, with_kwargs=True))
            handles.append(module.register_forward_hook(end))
        yield
        require(not active, "incomplete hook")
    finally:
        for handle in handles:
            handle.remove()


def _dispatch(enabled, repetitions):
    return dict(
        stats=dict(cpu=8 * repetitions if enabled else 0, npu=0, fallback=0),
        hits={k: n * repetitions for k, n in HITS.items()} if enabled else {},
        restored=True,
    )


def _checked(op, enabled, n):
    row = dict(stats=op.stats, hits=op.hits, restored=op.restored)
    require(row == _dispatch(enabled, n), "missing norm activation or rollback")
    return row


def _gate(model, paths, spec, gold):
    import torch
    from switch_patch import applied_norm
    from switch_state_capture import _round, _cached, weights

    receipts = {}
    for arm in GATES:
        enabled = arm == "patched"
        with applied_norm(model, paths, enabled=enabled) as op, torch.inference_mode():
            trial = _round(model, list(model.model.layers), PROMPT, spec, _paths, _cached)
        require(
            digest(trial["steps"]) == digest(gold) and weights(model) == spec["weights_sha256"],
            "per-layer state, logits or weights changed at " + arm,
        )
        receipts[arm] = dict(**trial, dispatch=_checked(op, enabled, 1))
    return receipts


def _forward(model, prompt, profile, tokens):
    ids, cache = prompt, None
    generated = []
    events = []
    with _hooks(model, events) if profile else nullcontext():
        stamps = [perf_counter_ns()]
        for _ in range(4):
            output = _paths(model, ids, cache)
            cache = output.past_key_values
            ids = output.logits[:, -1, :].argmax(-1, keepdim=True)
            stamps.append(perf_counter_ns())
            generated.append(ids)
    # Hash after the last token. The timed interval contains no state fingerprints.
    actual = [digest(x[0].tolist()) for x in generated]
    require(actual == tokens, "greedy token drift")
    return dict(
        stamp_ns=stamps,
        step_ns=[b - a for a, b in zip(stamps, stamps[1:])],
        tokens_sha256=digest(actual),
        events=events,
    )


def _schedule():
    for stage, count in ROUNDS.items():
        for i in range(count):
            for arm in ARMS[::-1] if i % 2 else ARMS:
                yield stage, i, arm


def collect(root, protocol, spec, gold):
    import torch
    from switch_patch import applied_norm
    from switch_state_capture import weights

    model = _model(root, protocol)
    paths = [root / ("op-" + key) for key in sorted(HITS)]
    gate = _gate(model, paths, spec, gold)
    tokens = [step["token_sha256"] for step in gold]
    prompt = torch.tensor([PROMPT], dtype=torch.long, device="cpu")
    samples = []
    for stage, pair, arm in _schedule():
        enabled = arm == "patched"
        with applied_norm(model, paths, enabled=enabled) as op, torch.inference_mode():
            warm = _forward(model, prompt, False, tokens)
            require(op.hits == _dispatch(enabled, 1)["hits"], "missing warm-up activation")
            warm["hits"] = dict(op.hits)
            measured = _forward(model, prompt, stage == "profile", tokens)
        require(
            weights(model) == protocol["weights_sha256"] and prompt[0].tolist() == PROMPT,
            "modified input or model",
        )
        samples.append(
            dict(
                stage=stage,
                pair=pair,
                arm=arm,
                warmup=warm,
                measured=measured,
                dispatch=_checked(op, enabled, 2),
            )
        )
    return dict(protocol=protocol, gate=gate, samples=samples)


def _exclusive(events, seq, start, stop):
    """Reconstruct a call tree on the common clock. Subtract each direct child once."""
    layout = _layout(seq)
    require(len(events) == len(layout), "missing profile events")
    exclusive = {}
    stack = []
    prev = start
    for row in events:
        key, a, b = row["name"], row["start_ns"], row["end_ns"]
        require(
            key in layout
            and key not in exclusive
            and digest(row["shape"]) == digest(layout[key][1])
            and type(a) is type(b) is int
            and prev <= a < b <= stop,
            "invalid module call or shape",
        )
        prev = a
        while stack and stack[-1][1] <= a:
            stack.pop()
        parent = key.rpartition(".")[0]
        if parent in layout:
            require(
                stack and stack[-1][0] == parent and b <= stack[-1][1], "unbound or crossing child"
            )
            exclusive[parent] -= b - a
        else:
            require(not stack, "overlapping top-level calls")
        stack.append((key, b))
        exclusive[key] = b - a
    require(
        min(exclusive.values()) > 0 and sum(exclusive.values()) <= stop - start,
        "double-counted time",
    )
    return [(layout[k][0], "x".join(map(str, layout[k][1])), ns) for k, ns in exclusive.items()]


def _diagnose(windows):
    sums = Counter()
    shapes = defaultdict(Counter)
    wall = 0
    for span, rows in windows:
        wall += span
        for role, shape, ns in rows:
            sums[role] += ns
            shapes[role][shape] += 1
    return dict(
        wall_ns=wall,
        unattributed_ns=wall - sum(sums.values()),
        dominant_tracked=max(sorted(sums), key=sums.get),
        groups={
            k: dict(
                exclusive_ns=v,
                share=v / wall,
                calls=sum(shapes[k].values()),
                shapes=dict(shapes[k]),
            )
            for k, v in sums.items()
        },
    )


def _metrics(stamps):
    elapsed = stamps[-1] - stamps[0]
    return dict(
        first_token_ms=(stamps[1] - stamps[0]) / 1e6,
        mean_decode_interval_ms=(stamps[4] - stamps[1]) / 3e6,
        output_tokens_per_second=4e9 / elapsed,
    )


def summarize(raw, protocol, gold):
    require(digest(raw["protocol"]) == digest(protocol), "different study or probe")
    ids = set()
    require(set(raw["gate"]) == set(GATES), "missing state gate")
    for arm, row in raw["gate"].items():
        require(
            digest(row["steps"]) == digest(gold)
            and isinstance(row["run_id"], str)
            and len(row["run_id"]) == 64
            and row["run_id"] not in ids
            and digest(row["dispatch"]) == digest(_dispatch(arm == "patched", 1)),
            "changed activation, state or rollback",
        )
        ids.add(row["run_id"])
    schedule = list(_schedule())
    require(len(raw["samples"]) == len(schedule), "incomplete paired study")
    expected = digest([step["token_sha256"] for step in gold])
    times = {arm: [] for arm in ARMS}
    phases = {stage: {a: [] for a in ARMS} for stage in ("prefill", "decode")}
    previous = 0
    for sample, (stage, pair, arm) in zip(raw["samples"], schedule):
        require(
            sample["stage"] == stage
            and type(sample["pair"]) is int
            and sample["pair"] == pair
            and sample["arm"] == arm
            and digest(sample["warmup"]["hits"]) == digest(_dispatch(arm == "patched", 1)["hits"])
            and digest(sample["dispatch"]) == digest(_dispatch(arm == "patched", 2)),
            "changed arm order, hits or rollback",
        )
        for label in ("warmup", "measured"):
            run = sample[label]
            stamps = run["stamp_ns"]
            require(
                isinstance(stamps, list)
                and len(stamps) == 5
                and all(type(t) is int for t in stamps)
                and all(a < b for a, b in zip([previous] + stamps, stamps))
                and digest(run["step_ns"]) == digest([b - a for a, b in zip(stamps, stamps[1:])])
                and run["tokens_sha256"] == expected,
                "invalid monotonic arm or tokens",
            )
            previous = stamps[-1]
            events = run["events"]
            if label == "warmup" or stage == "timing":
                require(events == [], "hook present in timing")
                if label == "measured":
                    times[arm].append(_metrics(stamps))
                continue
            width = len(_layout(1))
            require(isinstance(events, list) and len(events) == width * 4, "incomplete profile")
            for i, (start, stop) in enumerate(zip(stamps, stamps[1:])):
                rows = _exclusive(
                    events[i * width : (i + 1) * width], 1 if i else len(PROMPT), start, stop
                )
                phases["decode" if i else "prefill"][arm].append((stop - start, rows))
    timing = {}
    for key in times["native"][0]:
        values = {a: [row[key] for row in times[a]] for a in ARMS}
        changes = [b / a - 1 for a, b in zip(values["native"], values["patched"])]
        timing[key] = dict(
            median={a: statistics.median(v) for a, v in values.items()},
            paired_relative_changes=changes,
            median_paired_change=statistics.median(changes),
        )
    profile = {}
    for phase, arms in phases.items():
        a, b = (_diagnose(arms[arm]) for arm in ARMS)
        profile[phase] = dict(
            native=a,
            patched=b,
            dominant_changed=a["dominant_tracked"] != b["dominant_tracked"],
            share_delta={
                role: b["groups"][role]["share"] - data["share"]
                for role, data in a["groups"].items()
            },
        )
    return dict(
        protocol=protocol,
        raw_sha256=digest(raw),
        state_gate="passed",
        rollback=True,
        timing=timing,
        profile=profile,
        scope="offline",
        synthetic=True,
        device_requested=False,
        service_evidence=False,
        deployment_permitted=False,
        decision="diagnostic_only",
    )


def run(probe, *, out=None, replay=None):
    require((out is None) != (replay is None), "choose output or replay")
    root = Path(probe).resolve()
    protocol, spec, gold = _source(root)
    if replay is not None:
        folder = Path(replay).resolve()
        report = summarize(_load(folder, "raw.json"), protocol, gold)
        require(digest(report) == digest(_load(folder, "report.json")), "study replay drift")
        return report
    folder = Path(out).resolve()
    require(
        root not in folder.parents and not Path(out).is_symlink(), "use a separate output directory"
    )
    folder.mkdir(exist_ok=False)
    raw = collect(root, protocol, spec, gold)
    _write(folder / "raw.json", raw)
    report = summarize(raw, protocol, gold)
    _write(folder / "report.json", report)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", required=True, type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--replay", type=Path)
    args = cli.parse_args()
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        USE_TF="0",
        USE_FLAX="0",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    report = run(**vars(args))
    print(json.dumps(dict(report, replayed=args.replay is not None), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
