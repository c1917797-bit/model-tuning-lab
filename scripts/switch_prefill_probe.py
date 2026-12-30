"""Compare cached continuations to fresh prefixes on the pinned tiny CPU model."""

import argparse
from contextlib import ExitStack
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

from switch_hybrid_cpu import target
from switch_qwen_cpu import _paths
from switch_state_capture import _cached, weights
from switch_trial import digest, require, script_id

LIMIT = 1e-5
CUTS = ((8, 8, 1), (16, 1), (8,) + (1,) * 9)


def _observe(model, ids, cache):
    """Observe actual layer calls without touching the model or exported state."""
    layers = list(model.model.layers)
    shapes, outputs = [], []

    def capture(module, args, kwargs, out):
        require(module is layers[len(shapes)], "reordered decoder call")
        shapes.append(list((args[0] if args else kwargs["hidden_states"]).shape))
        outputs.append((out[0] if isinstance(out, tuple) else out).clone())

    with ExitStack() as stack:
        for layer in layers:
            handle = layer.register_forward_hook(capture, with_kwargs=True)
            stack.callback(handle.remove)
        result = _paths(model, ids.contiguous(), cache)
    require(len(outputs) == len(layers), "missing decoder call")
    state = result.past_key_values
    logical = {
        f"{i}.{key}": value.clone()
        for i, kind in enumerate(model.config.layer_types)
        for key, value in _cached(state, i, kind).items()
    }
    return result.logits, shapes, outputs, logical, state


def _delta(left, right):
    require(left.shape == right.shape and left.dtype == right.dtype, "different tensor layout")
    value = (left - right).abs().max().item()
    require(value < float("inf"), "nonfinite prefix state")
    return value


def _compare(model, ids, cuts, references):
    cache, steps, pos = None, [], 0
    for width in cuts:
        stop = pos + width
        # A fresh full prefix never receives the cache under test. Compare
        # hidden rows on the new suffix, but the complete logical KV/GDN state.
        if stop not in references:
            references[stop] = _observe(model, ids[:, :stop], None)[:4]
        ref, _, layers, saved = references[stop]
        logits, shapes, hidden, states, cache = _observe(model, ids[:, pos:stop], cache)
        require(saved.keys() == states.keys(), "changed cache fields")
        delta = _delta(logits, ref[:, pos:])
        top = int((logits.argmax(-1) != ref[:, pos:].argmax(-1)).sum().item())
        require(len(hidden) == len(layers), "different layer count")
        each = [_delta(value, full[:, pos:]) for value, full in zip(hidden, layers)]
        errors = {key: _delta(value, saved[key]) for key, value in states.items()}
        steps.append(
            dict(
                prefix=stop,
                width=width,
                layer_inputs=shapes,
                layer_max_abs=each,
                cache_max_abs=errors,
                max_logit_delta=delta,
                top1_changes=top,
                aligned=top == 0 and max(delta, *each, *errors.values()) <= LIMIT,
            )
        )
        pos = stop
    require(pos == ids.shape[1], "incomplete prompt")
    first = next((s["prefix"] for s in steps if not s["aligned"]), None)
    return dict(
        batch=ids.shape[0],
        cuts=list(cuts),
        steps=steps,
        aligned=first is None,
        first_bad_prefix=first,
        top1_changes=sum(s["top1_changes"] for s in steps),
        max_logit_delta=max(s["max_logit_delta"] for s in steps),
    )


def run():
    """Only deterministic synthetic token IDs. Never request a checkpoint or a service."""
    import torch

    require(torch.__version__.endswith("+cpu"), "requires CPU-only torch")
    require(version("transformers") == "4.57.6", "requires reviewed Qwen3Next")
    require(torch.get_default_dtype() == torch.float32, "requires FP32")
    previous = torch.get_num_threads()
    rows = []
    try:
        torch.set_num_threads(1)
        with (
            tempfile.TemporaryDirectory() as work,
            torch.random.fork_rng(devices=[]),
            torch.device("cpu"),
            torch.inference_mode(),
        ):
            torch.random.default_generator.manual_seed(719)
            base = SimpleNamespace(vocab_size=128, hidden_size=32, intermediate_size=64)
            _, model = target(Path(work), base)
            identity = weights(model)
            for batch in (1, 5, 8, 16):
                ids = (torch.arange(batch * 17).reshape(batch, 17) * 13 + 7) % base.vocab_size
                references = {}
                rows.extend(_compare(model, ids, cuts, references) for cuts in CUTS)
            require(weights(model) == identity, "probe changed weights")
    finally:
        torch.set_num_threads(previous)
    return dict(
        schema="switch-prefill-probe/v1",
        scope="tiny_qwen3_next_cpu",
        synthetic=True,
        device_requested=False,
        deployment_permitted=False,
        performance_evidence=False,
        weights_sha256=identity,
        scripts={
            name: script_id(name + ".py")
            for name in (
                "switch_prefill_probe",
                "switch_hybrid_cpu",
                "switch_qwen_cpu",
                "switch_state_capture",
            )
        },
        torch=torch.__version__,
        transformers=version("transformers"),
        seed=719,
        tolerance=LIMIT,
        rows=rows,
        decision="shape_review_only" if all(r["aligned"] for r in rows) else "review_prefill_state",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    files = cli.add_mutually_exclusive_group()
    files.add_argument("--out", type=Path)
    files.add_argument("--replay", type=Path)
    args = cli.parse_args()
    report = run()
    if args.replay:
        require(
            digest(report) == digest(json.loads(args.replay.read_bytes())), "prefill probe drift"
        )
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")
    print(
        json.dumps(
            dict(decision=report["decision"], sha256=digest(report), replayed=bool(args.replay))
        )
    )
