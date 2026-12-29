"""Follow an audited CPU Prefill hotspot with a native, fixed-prefix chunk boundary study."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from statistics import median

import switch_gdn_profile as gdn
import switch_hybrid_study as hybrid
import switch_improve
from switch_adaptation import _load
from switch_qwen_cpu import _paths, _write
from switch_state_trace import _step
from switch_trial import digest, require, script_id
from validate_monkeypatch_package import digest as sha

ACTION = "compare_lengths_around_chunk_boundary"
LENGTHS = (5, 63, 64, 65, 127, 128)
ROUNDS = 4


def _prompt(n):
    return (hybrid.PROMPT * (1 + n // len(hybrid.PROMPT)))[:n]


def _schedule():
    for n in LENGTHS:
        yield "warmup", 0, n
    for i in range(ROUNDS):
        for n in LENGTHS[::-1] if i % 2 else LENGTHS:
            yield "measure", i, n
    for n in reversed(LENGTHS):
        yield "restored", 0, n


def _source(probe, study, feedback):
    # Always replay. A missing or unrelated decision cannot launch a new study.
    decision = switch_improve.run(probe, prior=study, replay=feedback)
    target = decision["targets"].get("prefill", {})
    require(
        decision.pop("replayed") is True
        and decision["feedback"]["action"] == "profile_native_gdn"
        and decision["feedback"]["operator_enabled"] is False
        and target.get("next_action") == ACTION
        and target.get("largest_tracked") == gdn.CHUNK,
        "verified feedback did not request the Prefill chunk boundary study",
    )
    base, spec, gold = gdn._source(probe)
    case = _load(probe, "case.json")
    limit = _load(probe / "target", "config.json")["max_position_embeddings"]
    example_limit = case["baseline"]["max_model_len"]
    site = base["sites"][gdn.CHUNK]
    require(
        limit == 128
        and example_limit == 64
        and site["source_chunk_size"] == 64
        and max(LENGTHS) <= limit
        and base["native_only"] is True
        and all(target["within_gdn"].get(k) == v for k, v in site.items()),
        "different chunk implementation or length bounds",
    )
    protocol = dict(
        schema="switch-gdn-lengths/v1",
        scope="offline",
        synthetic=True,
        native_only=True,
        phase="prefill",
        direct_forward_only=True,
        decode_steps=0,
        action=ACTION,
        feedback_sha256=digest(decision),
        study_sha256=decision["feedback"]["comparison_sha256"],
        profile_sha256=decision["profile_sha256"],
        base_sha256=digest(base),
        script_sha256=script_id("switch_gdn_lengths.py"),
        source_sha256=base["source_sha256"],
        sites=base["sites"],
        device="cpu",
        threads=1,
        clock="perf_counter_ns",
        framework=base["framework"],
        weights_sha256=base["weights_sha256"],
        dtype="FP32",
        batch=1,
        model_max_position_embeddings=limit,
        example_max_model_len=example_limit,
        lengths=list(LENGTHS),
        input_sha256={str(n): digest(_prompt(n)) for n in LENGTHS},
        warmups_per_length=1,
        rounds=ROUNDS,
    )
    return protocol, case, spec, gold[0]


def _spec(spec, n):
    # This is one direct CPU call into the stored 128-position model. Do not
    # alter the serving baseline or issue a service probe for longer prefixes.
    return dict(spec, prompt_tokens=n, input_sha256=digest(_prompt(n)), decode_steps=0)


def collect(probe, protocol, case, spec, gold):
    import torch
    from switch_state_capture import _round, _cached, weights

    model = hybrid._model(probe, protocol)
    layers = list(model.model.layers)
    samples = []
    refs = {5: digest(gold)}
    with torch.inference_mode():
        for stage, i, n in _schedule():
            windows = []
            local = _spec(spec, n)
            with gdn._observe(model, windows) if stage == "measure" else nullcontext():
                trial = _round(model, layers, _prompt(n), local, _paths, _cached)
            (step,) = trial["steps"]
            _step(step, 0, case, local, None)
            require(
                refs.setdefault(n, digest(step)) == digest(step)
                and weights(model) == protocol["weights_sha256"],
                "changed native weights or states",
            )
            samples.append(
                dict(
                    stage=stage,
                    round=i,
                    length=n,
                    run_id=trial["run_id"],
                    state=step,
                    windows=windows,
                )
            )
    return dict(protocol=protocol, samples=samples, rollback=True)


def _metric(n, values, reference, protocol):
    chunk = protocol["sites"][gdn.CHUNK]["source_chunk_size"]
    return dict(
        chunk_calls=len(values) * len(gdn.LAYERS),
        chunk_size=chunk,
        inferred_padding_tokens=(-n) % chunk,
        inferred_chunks=(n + chunk - 1) // chunk,
        chunk_total_ns=sum(values),
        chunk_pair_ns=values,
        median_chunk_pair_ns=median(values),
        median_ns_per_input_token=median(values) / n,
        median_forward_order_ns=median(values[::2]),
        median_reverse_order_ns=median(values[1::2]),
        state_sha256=reference,
        exceeds_example_max_model_len=n > protocol["example_max_model_len"],
    )


def summarize(raw, protocol, case, spec, gold):
    schedule = list(_schedule())
    require(
        digest(raw["protocol"]) == digest(protocol)
        and raw["rollback"] is True
        and len(raw["samples"]) == len(schedule),
        "wrong feedback, schedule or rollback",
    )
    seen = set()
    previous = 0
    refs = {5: digest(gold)}
    spans = {n: [] for n in LENGTHS}
    for sample, slot in zip(raw["samples"], schedule):
        stage, i, n = slot
        uid = sha(sample["run_id"], "CPU invocation")
        require(
            uid not in seen
            and digest([sample["stage"], sample["round"], sample["length"]]) == digest(slot),
            "reused run or different ordering",
        )
        seen.add(uid)
        row = sample["state"]
        _step(row, 0, case, _spec(spec, n), None)
        require(refs.setdefault(n, digest(row)) == digest(row), "different per-length state")
        windows = sample["windows"]
        if stage != "measure":
            require(windows == [], "warm-up or restoration must not contain measured windows")
            continue
        require(
            digest([(r["step"], r["layer"]) for r in windows])
            == digest([(0, k) for k in gdn.LAYERS]),
            "missing or repeated Prefill layer",
        )
        for window in windows:
            a, b = window["start_ns"], window["end_ns"]
            require(type(a) is type(b) is int and previous <= a < b, "invalid GDN chronology")
            previous = b
        # _phase also checks the actual branch, argument shapes, call order,
        # interval containment and non-overlap of every child in each GDN.
        phase = gdn._phase(windows, n, protocol["sites"])
        spans[n].append(phase["groups"][gdn.CHUNK]["exclusive_ns"])
    profile = {str(n): _metric(n, ns, refs[n], protocol) for n, ns in spans.items()}
    boundary = {}
    for a, b in ((63, 64), (64, 65), (127, 128)):
        ratios = [right / left for left, right in zip(spans[a], spans[b])]
        boundary[f"{a}_to_{b}"] = dict(
            paired_ratios=ratios,
            median_paired_ratio=median(ratios),
            median_forward_ratio=median(ratios[::2]),
            median_reverse_ratio=median(ratios[1::2]),
        )
    return dict(
        protocol=protocol,
        profile=profile,
        boundary=boundary,
        raw_sha256=digest(raw),
        state_gate="passed",
        rollback=True,
        scope="offline",
        synthetic=True,
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
        decision="diagnostic_only",
    )


def run(probe, *, feedback, study=None, out=None, replay=None):
    require((out is None) != (replay is None), "choose output or replay")
    target = Path(out if out is not None else replay)
    require(
        not target.is_symlink()
        and all(
            not os.fspath(p).startswith(("//", "\\\\"))
            for p in (target, probe, study, feedback)
            if p is not None
        ),
        "local directories only",
    )
    root = Path(probe).resolve()
    folder = target.resolve()
    prior = Path(feedback).resolve()
    comparison = Path(study).resolve() if study is not None else prior / "study"
    require(
        folder != prior
        and all(
            folder != src and src not in folder.parents and folder not in src.parents
            for src in (root, comparison, prior / "gdn")
        ),
        "use a separate diagnostic directory",
    )
    args = _source(root, study, prior)
    if replay is not None:
        report = summarize(_load(folder, "raw.json"), *args)
        require(digest(report) == digest(_load(folder, "report.json")), "length study replay drift")
        return report
    folder.mkdir(exist_ok=False)
    raw = collect(root, *args)
    _write(folder / "raw.json", raw)
    report = summarize(raw, *args)
    _write(folder / "report.json", report)
    return report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", type=Path, required=True)
    cli.add_argument("--study", type=Path, help="external paired study originally used by feedback")
    cli.add_argument("--feedback", type=Path, required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--replay", type=Path)
    args = cli.parse_args(argv)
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
    print(
        json.dumps(
            dict(run(**vars(args)), replayed=args.replay is not None), indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
