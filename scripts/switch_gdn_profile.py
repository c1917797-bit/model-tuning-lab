"""Attribute native tiny Qwen3Next CPU GDN calls, never enable a candidate operator."""

import argparse
import ast
from collections import Counter
from contextlib import contextmanager, ExitStack
import functools
import json
import os
from pathlib import Path
import re
from time import perf_counter_ns

from switch_adaptation import _load
from switch_gated_norm import SOURCE
import switch_hybrid_study as study
from switch_qwen_cpu import _paths, _write
from switch_trial import digest, require, script_id
from switch_upstream import FILENAME

LAYERS = (0, 2)
ROUNDS = 3
OWNER = "Qwen3NextGatedDeltaNet"
MODULES = {
    "in_proj_qkvz": "Linear",
    "in_proj_ba": "Linear",
    "conv1d": "Conv1d",
    "norm": "Qwen3NextRMSNormGated",
    "out_proj": "Linear",
}
ORDERING = "fix_query_key_value_ordering"
CHUNK = "chunk_gated_delta_rule"
RECURRENT = "recurrent_gated_delta_rule"
UPDATE = "causal_conv1d_update"


def _sites(source):
    """Resolve calls against the exact upstream file already authenticated by study._source."""
    import hashlib

    require(hashlib.sha256(source).hexdigest() == SOURCE, "unreviewed decoder revision")
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == OWNER)
    forward = next(n for n in cls.body if getattr(n, "name", None) == "forward")
    sites = {}
    for name in (*MODULES, ORDERING, CHUNK, RECURRENT, UPDATE):
        calls = [
            node
            for node in ast.walk(forward)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == name
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "self"
        ]
        require(len(calls) == 1, "missing or ambiguous GDN call site")
        if name in MODULES:
            owner = MODULES[name]
            symbol = ("" if name == "norm" else "torch.nn.") + owner + ".forward"
        else:
            symbol = OWNER + "." + ORDERING if name == ORDERING else "torch_" + name
        site = sites[name] = dict(source_line=calls[0].lineno, implementation=symbol)
        if name in (CHUNK, RECURRENT, UPDATE):
            function = next(f for f in tree.body if getattr(f, "name", None) == symbol)
            site["definition_line"] = function.lineno
            if name == CHUNK:
                args = function.args
                defaults = dict(
                    zip([a.arg for a in args.args[-len(args.defaults) :]], args.defaults)
                )
                site["source_chunk_size"] = ast.literal_eval(defaults["chunk_size"])
    return sites


def _source(root):
    base, spec, gold = study._source(root)
    sites = _sites((root / FILENAME).read_bytes())
    protocol = dict(
        base,
        schema="switch-gdn-profile/v1",
        native_only=True,
        source_file=FILENAME,
        source_sha256=SOURCE,
        sites=sites,
        script_sha256=script_id("switch_gdn_profile.py"),
        layers=list(LAYERS),
        repeats=ROUNDS,
        warmups=1,
    )
    for key in ("warmups_per_arm", "rounds"):
        protocol.pop(key)
    return protocol, spec, gold


def _layout(seq):
    """Ordered tensor inputs and outputs on the pinned two-layer GDN path."""
    hidden = [1, seq, 32]
    qkvz = [1, seq, 1056]
    ba = [1, seq, 8]
    key = [1, seq, 2, 8]
    expanded = [1, seq, 4, 8]
    value = [1, seq, 4, 128]
    gate = [1, seq, 4]
    conv = [1, 544, seq]
    state = [1, 4, 8, 128]
    norm = [4 * seq, 128]
    result = {
        "in_proj_qkvz": ([hidden], [qkvz]),
        "in_proj_ba": ([hidden], [ba]),
        ORDERING: ([qkvz, ba], [key, key, value, value, gate, gate]),
    }
    delta = [expanded, expanded, value, gate, gate]
    if seq == 1:
        result[UPDATE] = ([conv, [1, 544, 4], [544, 4]], [conv])
        result[RECURRENT] = (delta + [state], [value, state])
    else:
        result["conv1d"] = ([conv], [[1, 544, seq + 3]])
        result[CHUNK] = (delta, [value, state])
    result["norm"] = ([norm, norm], [norm])
    result["out_proj"] = ([[1, seq, 512]], [hidden])
    return result


def _shapes(values):
    import torch

    require(
        all(
            isinstance(x, torch.Tensor) and x.device.type == "cpu" and x.dtype == torch.float32
            for x in values
        ),
        "expected CPU FP32 GDN tensors",
    )
    return [list(x.shape) for x in values]


def _event(key, start, end, args, kwargs, out):
    if key in (CHUNK, RECURRENT):
        require(
            set(kwargs)
            == {"g", "beta", "initial_state", "output_final_state", "use_qk_l2norm_in_kernel"}
            and kwargs["output_final_state"] is True
            and kwargs["use_qk_l2norm_in_kernel"] is True
            and (kwargs["initial_state"] is None) == (key == CHUNK),
            "changed delta rule signature",
        )
        args = (*args, kwargs["g"], kwargs["beta"])
        if key == RECURRENT:
            args += (kwargs["initial_state"],)
    elif key == UPDATE:
        require(not kwargs and args[3:] == (None, "silu"), "different decode convolution")
        args = args[:3]
    else:
        require(not kwargs, "changed GDN call signature")
    return dict(
        name=key,
        start_ns=start,
        end_ns=end,
        input_shapes=_shapes(args),
        output_shapes=_shapes(out if isinstance(out, tuple) else (out,)),
    )


@contextmanager
def _bind(obj, key, wrapper):
    """Preserve inherited methods as inherited, and instance functions by identity."""
    direct = key in vars(obj)
    original = getattr(obj, key)
    setattr(obj, key, wrapper)
    try:
        yield
    finally:
        require(vars(obj).get(key) is wrapper, "GDN instrumentation ownership changed")
        if direct:
            setattr(obj, key, original)
        else:
            delattr(obj, key)
        require(
            getattr(obj, key) == original and (key in vars(obj)) == direct, "GDN rollback failed"
        )


def _child(original, key, pending):
    @functools.wraps(original)
    def call(*args, **kwargs):
        begin = perf_counter_ns()
        out = original(*args, **kwargs)
        end = perf_counter_ns()
        pending.append((key, begin, end, args, kwargs, out))
        return out

    return call


def _parent(original, index, pending, windows):
    @functools.wraps(original)
    def call(*args, **kwargs):
        require(not pending, "unexpected calls outside GDN")
        start = perf_counter_ns()
        output = original(*args, **kwargs)
        stop = perf_counter_ns()
        # Convert references to dimensions only after closing the enclosing interval.
        hidden = args[0] if args else kwargs["hidden_states"]
        windows.append(
            dict(
                layer=index,
                step=len(windows) // len(LAYERS),
                start_ns=start,
                end_ns=stop,
                io_shapes=_shapes((hidden, output)),
                events=[_event(*event) for event in pending],
            )
        )
        pending.clear()
        return output

    return call


@contextmanager
def _observe(model, windows):
    import torch
    from transformers.models.qwen3_next import modeling_qwen3_next as backend

    with ExitStack() as stack:
        for index in LAYERS:
            block = model.model.layers[index].linear_attn
            require(
                type(block) is backend.Qwen3NextGatedDeltaNet
                and block.layer_idx == index
                and "forward" not in vars(block)
                and ORDERING not in vars(block),
                "unexpected GDN owner",
            )
            pending = []
            for name, kind in MODULES.items():
                module = getattr(block, name)
                expected = (
                    backend.Qwen3NextRMSNormGated if name == "norm" else getattr(torch.nn, kind)
                )
                require(
                    type(module) is expected and "forward" not in vars(module),
                    "foreign or patched module",
                )
                stack.enter_context(_bind(module, "forward", _child(module.forward, name, pending)))
            for key in (ORDERING, CHUNK, RECURRENT, UPDATE):
                fn = getattr(block, key)
                if key != ORDERING:
                    require(
                        fn is getattr(backend, "torch_" + key),
                        "unexpected fused or patched callable",
                    )
                stack.enter_context(_bind(block, key, _child(fn, key, pending)))
            stack.enter_context(
                _bind(block, "forward", _parent(block.forward, index, pending, windows))
            )
        yield


def collect(root, protocol, spec, gold):
    import torch
    from switch_state_capture import _round, _cached, weights

    model = study._model(root, protocol)

    def capture():
        state = _round(model, list(model.model.layers), study.PROMPT, spec, _paths, _cached)
        require(
            digest(state["steps"]) == digest(gold) and weights(model) == spec["weights_sha256"],
            "changed CPU weights, logits, tokens or layer states",
        )
        return state

    with torch.inference_mode():
        warm = capture()
        runs = []
        for _ in range(ROUNDS):
            windows = []
            with _observe(model, windows):
                state = capture()
            runs.append(dict(**state, windows=windows))
        restored = capture()
    return dict(protocol=protocol, warmup=warm, runs=runs, restored=restored, rollback=True)


def _phase(windows, seq, sites):
    layout = _layout(seq)
    elapsed = 0
    spent = Counter()
    for window in windows:
        start, stop = window["start_ns"], window["end_ns"]
        require(
            digest(window["io_shapes"]) == digest([[1, seq, 32]] * 2)
            and [e["name"] for e in window["events"]] == list(layout),
            "changed GDN shape, order or coverage",
        )
        previous = start
        elapsed += stop - start
        for event in window["events"]:
            key = event["name"]
            a, b = event["start_ns"], event["end_ns"]
            require(
                type(a) is type(b) is int
                and previous <= a < b <= stop
                and digest((event["input_shapes"], event["output_shapes"])) == digest(layout[key]),
                "invalid GDN time or tensor dimensions",
            )
            spent[key] += b - a
            previous = b
    groups = {}
    for key, (inputs, outputs) in layout.items():
        groups[key] = dict(
            calls=len(windows),
            exclusive_ns=spent[key],
            share=spent[key] / elapsed,
            input_shapes=inputs,
            output_shapes=outputs,
            **sites[key],
        )
    if CHUNK in groups:
        chunk = groups[CHUNK]
        chunk["inferred_padding_tokens"] = (-seq) % chunk["source_chunk_size"]
    residual = elapsed - sum(spent.values())
    return dict(
        gdn_calls=len(windows),
        gdn_ns=elapsed,
        unattributed_ns=residual,
        unattributed_share=residual / elapsed,
        dominant_tracked=max(sorted(spent), key=spent.get),
        groups=groups,
    )


def summarize(raw, protocol, gold):
    require(
        digest(raw["protocol"]) == digest(protocol)
        and raw["rollback"] is True
        and len(raw["runs"]) == ROUNDS,
        "different source, rounds or failed rollback",
    )
    seen = set()
    for row in [raw["warmup"], *raw["runs"], raw["restored"]]:
        uid = row["run_id"]
        require(
            isinstance(uid, str)
            and re.fullmatch("[a-f0-9]{64}", uid)
            and uid != "0" * 64
            and uid not in seen
            and digest(row["steps"]) == digest(gold),
            "duplicate or changed CPU trajectory",
        )
        seen.add(uid)
    phases = {"prefill": [], "decode": []}
    expected = [(step, layer) for step in range(4) for layer in LAYERS]
    previous = 0
    for run in raw["runs"]:
        rows = run["windows"]
        require(
            digest([(r["step"], r["layer"]) for r in rows]) == digest(expected),
            "missing or reordered GDN layers",
        )
        for row in rows:
            a, b = row["start_ns"], row["end_ns"]
            require(type(a) is type(b) is int and previous <= a < b, "invalid GDN window")
            previous = b
            phases["decode" if row["step"] else "prefill"].append(row)
    profile = {
        k: _phase(v, 1 if k == "decode" else len(study.PROMPT), protocol["sites"])
        for k, v in phases.items()
    }
    return dict(
        protocol=protocol,
        profile=profile,
        raw_sha256=digest(raw),
        scope="offline",
        synthetic=True,
        state_gate="passed",
        rollback=True,
        device_requested=False,
        service_evidence=False,
        deployment_permitted=False,
        decision="diagnostic_only",
    )


def run(probe, *, out=None, replay=None):
    require((out is None) != (replay is None), "choose output or replay")
    require(
        all(
            not os.fspath(p).startswith(("//", "\\\\"))
            for p in (probe, out, replay)
            if p is not None
        ),
        "local directories only",
    )
    root = Path(probe).resolve()
    protocol, spec, gold = _source(root)
    if replay is not None:
        folder = Path(replay).resolve()
        report = summarize(_load(folder, "raw.json"), protocol, gold)
        require(digest(report) == digest(_load(folder, "report.json")), "GDN replay drift")
        return report
    folder = Path(out).resolve()
    require(root not in folder.parents and not Path(out).is_symlink(), "separate output required")
    folder.mkdir(exist_ok=False)
    raw = collect(root, protocol, spec, gold)
    _write(folder / "raw.json", raw)
    report = summarize(raw, protocol, gold)
    _write(folder / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--replay", type=Path)
    args = parser.parse_args()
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
