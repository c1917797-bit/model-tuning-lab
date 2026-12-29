"""Replayable numerical inspection of the pinned native CPU decode convolution."""

import argparse
import base64
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

import switch_gdn_profile as gdn
import switch_hybrid_study as hybrid
import switch_improve
from switch_adaptation import _load, _read
from switch_qwen_cpu import _paths, _write
from switch_trial import digest, require, script_id

CHANNELS = 544
KERNEL = 4
DECODE = 3
ATOL, RTOL = 1e-6, 1e-5
FIELDS = dict(before=4, input=1, concat=5, after=4, convolution=2, activation=1)
LAYERS = gdn.LAYERS
STORAGE = dict(
    same_cache=True,
    inplace=True,
    distinct_concat=True,
    distinct_convolution=True,
    distinct_output=True,
    weight_view=True,
)


def _protocol(root, study, feedback):
    prior = switch_improve.run(root, prior=study, replay=feedback)
    target = prior["targets"].get("decode", {})
    require(
        prior["replayed"] is True
        and prior["feedback"]["action"] == "profile_native_gdn"
        and target.get("next_action") == "inspect_convolution_history"
        and target.get("largest_tracked") == gdn.UPDATE,
        "no reviewed native decode convolution diagnostic requested",
    )
    profile, spec, gold = gdn._source(root)
    site = profile["sites"][gdn.UPDATE]
    require(
        site["definition_line"] == 418
        and site["source_line"] == 695
        and all(target["within_gdn"][k] == v for k, v in site.items())
        and spec["decode_steps"] == DECODE,
        "different upstream decode implementation",
    )
    protocol = dict(
        schema="switch-conv-history/v1",
        feedback_sha256=digest({k: v for k, v in prior.items() if k != "replayed"}),
        script_sha256=script_id("switch_conv_history.py"),
        source=dict(
            file=profile["source_file"],
            sha256=profile["source_sha256"],
            **site,
            concat_line=428,
            copy_line=429,
            convolution_line=430,
            activation_line=431,
        ),
        **{
            k: profile[k]
            for k in (
                "probe_sha256",
                "weights_sha256",
                "framework",
                "input_sha256",
                "reference_sha256",
            )
        },
        device="cpu",
        dtype="FP32",
        atol=ATOL,
        rtol=RTOL,
    )
    return protocol, spec, gold


def _weights(root, expected):
    """Read only the pinned local shards into arrays, without loading model code."""
    from safetensors.numpy import load

    arrays = {}
    for i in (1, 2):
        blob = _read(root / "target", f"model-{i:05d}-of-00002.safetensors")
        require(len(blob) <= 2**20, "expected tiny CPU shard")
        shard = load(blob)
        require(not arrays.keys() & shard.keys(), "overlapping tiny shards")
        arrays.update(shard)
    require(
        all(a.dtype == np.dtype("<f4") for a in arrays.values())
        and digest(
            [
                [name, list(a.shape), "torch.float32", hashlib.sha256(a.tobytes()).hexdigest()]
                for name, a in sorted(arrays.items())
            ]
        )
        == expected,
        "different tiny model weights",
    )
    return {i: arrays[f"model.layers.{i}.linear_attn.conv1d.weight"] for i in LAYERS}


def _pack(tensor):
    require(
        tensor.device.type == "cpu" and str(tensor.dtype) == "torch.float32", "expected CPU FP32"
    )
    data = tensor.detach().numpy().tobytes()
    return dict(shape=list(tensor.shape), fp32_le=base64.b64encode(data).decode("ascii"))


def _address(tensor):
    # Compare live storage only. Process addresses are never serialized.
    return tensor.untyped_storage().data_ptr()


@contextmanager
def _observe(function, owners, rows):
    """Trace only the pinned Python fallback. No replacement method or kernel."""
    require(sys.gettrace() is None, "run without a debugger or another tracer")
    states = {}

    def trace(frame, event, arg):
        if event != "call" or frame.f_code is not function.__code__:
            return None
        caller = frame.f_back.f_locals
        owner = caller["self"]
        layer = owner.layer_idx
        require(layer in owners and owners[layer] is owner, "unexpected GDN owner")
        cache = caller["cache_params"]
        args = frame.f_locals
        state, x, weight = (args[k] for k in ("conv_state", "hidden_states", "weight"))
        require(
            args["bias"] is None and state is cache.conv_states[layer], "different cache or bias"
        )
        previous = states.setdefault(layer, (cache, state, _address(state)))
        require(
            previous[0] is cache
            and previous[1] is state
            and previous[2] == _address(state)
            and len({_address(entry[1]) for entry in states.values()}) == len(states),
            "replaced or shared layer history",
        )
        row = dict(
            step=len(rows) // len(LAYERS) + 1, layer=layer, before=_pack(state), input=_pack(x)
        )
        outputs = []

        def watch(frame, event, value):
            if event == "line" and frame.f_lineno == 431:
                # The native convolution is still live before the slice and SiLU.
                outputs.append(frame.f_locals["out"])
            elif event == "return":
                require(len(outputs) == 1 and value is not None, "missed native convolution")
                conv = outputs[0]
                joined = frame.f_locals["hidden_states_new"]
                occupied = {_address(state), _address(x)}
                row.update(
                    after=_pack(state),
                    concat=_pack(joined),
                    convolution=_pack(conv),
                    activation=_pack(value),
                    storage=dict(
                        same_cache=state is cache.conv_states[layer],
                        inplace=previous[2] == _address(state),
                        distinct_concat=_address(joined) not in occupied,
                        distinct_convolution=_address(conv) not in occupied | {_address(joined)},
                        distinct_output=_address(value)
                        not in occupied | {_address(joined), _address(conv)},
                        weight_view=weight.data_ptr() == owner.conv1d.weight.data_ptr(),
                    ),
                )
                rows.append(row)
            return watch

        return watch

    try:
        sys.settrace(trace)
        yield
    finally:
        sys.settrace(None)


def collect(root, protocol, spec, gold):
    import torch
    from switch_state_capture import _cached, _round, weights
    from transformers.models.qwen3_next.modeling_qwen3_next import torch_causal_conv1d_update

    # Both follow-ups share hybrid._model's single-thread CPU contract.
    # Restore the CPU RNG consumed by construction before the next diagnostic.
    rng = torch.get_rng_state()
    try:
        model = hybrid._model(root, protocol)
    finally:
        torch.set_rng_state(rng)
    owners = {i: model.model.layers[i].linear_attn for i in LAYERS}
    require(
        all(obj.causal_conv1d_update is torch_causal_conv1d_update for obj in owners.values())
        and torch_causal_conv1d_update.__code__.co_firstlineno == 418,
        "expected the pinned native fallback",
    )
    events = []
    with torch.inference_mode(), _observe(torch_causal_conv1d_update, owners, events):
        state = _round(model, list(model.model.layers), hybrid.PROMPT, spec, _paths, _cached)
    require(
        sys.gettrace() is None
        and weights(model) == spec["weights_sha256"]
        and digest(state["steps"]) == digest(gold),
        "tracer, weights or native trajectory changed",
    )
    return dict(protocol=protocol, state=state, events=events)


def _array(item, width):
    shape = [1, CHANNELS, width]
    require(
        set(item) == {"shape", "fp32_le"}
        and digest(item["shape"]) == digest(shape)
        and isinstance(item["fp32_le"], str)
        and len(item["fp32_le"]) == ((CHANNELS * width * 4 + 2) // 3) * 4,
        "wrong convolution tensor shape or byte count",
    )
    data = base64.b64decode(item["fp32_le"], validate=True)
    result = np.frombuffer(data, dtype="<f4").reshape(shape)
    require(np.isfinite(result).all(), "non-finite convolution data")
    return result


def _check_numeric(actual, expected, label):
    error = np.abs(actual.astype(np.float64) - expected)
    require(np.all(error <= ATOL + RTOL * np.abs(expected)), "wrong native " + label)
    return float(error.max())


def _check_event(row, weight, gold):
    require(
        set(row) == set(FIELDS) | {"layer", "step", "storage"}
        and digest(row["storage"]) == digest(STORAGE),
        "unexpected storage or event",
    )
    layer, step = row["layer"], row["step"]
    a = {name: _array(row[name], width) for name, width in FIELDS.items()}
    for name, index in (("before", step - 1), ("after", step)):
        state = a[name]
        expected = dict(
            shape=list(state.shape),
            dtype="FP32",
            sha256=hashlib.sha256(state.tobytes()).hexdigest(),
        )
        require(
            digest(expected) == digest(gold[index]["layers"][layer]["conv"]), "cache history drift"
        )
    full = np.concatenate((a["before"], a["input"]), axis=-1)
    require(
        full.tobytes() == a["concat"].tobytes()
        and full[:, :, -KERNEL:].tobytes() == a["after"].tobytes(),
        "wrong concatenation or causal cache shift",
    )
    require(weight.shape == (CHANNELS, 1, KERNEL) and np.isfinite(weight).all(), "wrong filter")
    # Independent reference, no framework convolution, SiLU, or model replay.
    windows = np.lib.stride_tricks.sliding_window_view(full.astype(np.float64), KERNEL, axis=-1)
    dots = np.sum(windows * weight, axis=-1)
    tail = dots[..., -1:]
    activated = tail / (1.0 + np.exp(-tail))
    return dict(
        convolution=_check_numeric(a["convolution"], dots, "convolution"),
        activation=_check_numeric(a["activation"], activated, "SiLU output"),
    )


def summarize(raw, protocol, gold, weights):
    state = raw["state"]
    require(
        set(raw) == {"protocol", "state", "events"}
        and set(state) == {"steps", "run_id"}
        and re.fullmatch("[0-9a-f]{64}", state["run_id"])
        and state["run_id"] != "0" * 64
        and digest(raw["protocol"]) == digest(protocol)
        and digest(state["steps"]) == digest(gold) == protocol["reference_sha256"],
        "changed native trajectory or convolution protocol",
    )
    events = raw["events"]
    order = [(s, i) for s in range(1, DECODE + 1) for i in LAYERS]
    require(
        digest([(r["step"], r["layer"]) for r in events]) == digest(order),
        "missing, duplicate or reordered decoder events",
    )
    errors = [_check_event(row, weights[row["layer"]], gold) for row in events]
    calls = len(events)
    consumed = calls * CHANNELS * KERNEL
    computed = consumed * FIELDS["convolution"]
    return dict(
        schema=protocol["schema"],
        source=protocol["source"],
        scope="offline",
        synthetic=True,
        feedback_sha256=protocol["feedback_sha256"],
        raw_sha256=digest(raw),
        native_only=True,
        operator_enabled=False,
        state_gate="passed",
        layers=list(LAYERS),
        decode_steps=DECODE,
        calls=calls,
        max_abs_error={k: max(e[k] for e in errors) for k in ("convolution", "activation")},
        totals=dict(
            computed_macs=computed,
            used_macs=consumed,
            discarded_macs=computed - consumed,
            cat_write_bytes=calls * CHANNELS * FIELDS["concat"] * 4,
            cache_copy_bytes=calls * CHANNELS * KERNEL * 4,
        ),
        storage=dict(inplace_updates=calls, distinct_concat=calls, distinct_output=calls),
        decision="diagnostic_only",
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )


def run(probe, *, study=None, feedback, out=None, replay=None):
    require((out is None) != (replay is None), "choose output or replay")
    paths = [Path(p) for p in (probe, feedback, study, out, replay) if p is not None]
    require(
        all(not os.fspath(p).startswith(("//", "\\\\")) and not p.is_symlink() for p in paths),
        "expected local directories",
    )
    root = Path(probe).resolve()
    prior = Path(feedback).resolve()
    folder = Path(out if out is not None else replay).resolve()
    protected = [root, prior / "study", prior / "gdn"]
    if study is not None:
        protected.append(Path(study).resolve())
    require(
        folder != prior
        and folder not in prior.parents
        and (prior not in folder.parents or folder == prior / "followup" / "convolution")
        and all(
            folder != p and p not in folder.parents and folder not in p.parents for p in protected
        ),
        "use a separate diagnostic directory",
    )
    protocol, spec, gold = _protocol(root, study, prior)
    weights = _weights(root, protocol["weights_sha256"])
    if replay is not None:
        report = summarize(_load(folder, "raw.json"), protocol, gold, weights)
        require(
            digest(report) == digest(_load(folder, "report.json")), "changed convolution report"
        )
        return report
    folder.mkdir(parents=True, exist_ok=False)
    raw = collect(root, protocol, spec, gold)
    _write(folder / "raw.json", raw)
    report = summarize(raw, protocol, gold, weights)
    _write(folder / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--feedback", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--replay", type=Path)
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
    print(json.dumps(run(**vars(parser.parse_args(argv))), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
