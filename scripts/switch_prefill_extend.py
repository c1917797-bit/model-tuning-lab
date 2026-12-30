"""Recheck a prefill review and cover per-request limits 1..16 on held-out CPU inputs."""

import argparse
from itertools import accumulate
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import switch_prefill_review as review
from switch_prefill_review import BATCHES, choose, delivery, probe
from switch_trial import digest, require, script_id

LIMITS = tuple(range(1, 17))


def schedules(limit):
    """One lower bound on calls, plus a native route with no multi-token continuation."""
    require(type(limit) is int and limit in LIMITS, "expected a limit in 1..16")
    n, tail = divmod(16, limit)
    packed = (limit,) * n + ((tail,) if tail else ()) + (1,)
    serial = (limit,) + (1,) * (17 - limit)
    return packed, serial


def needs_trial(native, batch, limit):
    packed, _ = schedules(limit)
    best = choose(native, [], batch=batch, limit=limit)
    return best["calls"] is None or best["calls"] > len(packed)


def _screen(model, package, pins, torch):
    # Independent second prompt family. Never borrow a row from the discovery input.
    cuts = sorted({c for n in LIMITS for c in schedules(n)})
    ends = sorted({n for c in cuts for n in accumulate(c)})
    inputs = {}
    native = []
    pending = []
    for b in BATCHES:
        ids = (torch.arange(b * 17).reshape(b, 17) * 23 + 41) % 128
        refs = {n: probe._observe(model, ids[:, :n], None)[:4] for n in ends}
        inputs[b] = ids, refs
        native.extend(probe._compare(model, ids, c, refs) for c in cuts)
        pending.extend((b, schedules(n)[0]) for n in LIMITS if needs_trial(native, b, n))

    def capture():
        return [probe._compare(model, inputs[b][0], c, inputs[b][1]) for b, c in pending]

    reference = [
        next(r for r in native if r["batch"] == b and r["cuts"] == list(c)) for b, c in pending
    ]
    patched = []
    counts = dict(hit=0, fallback=0)
    if pending:
        with patch.dict(os.environ, {delivery.SWITCH: "1"}):
            with delivery.applied(package, model, **pins) as stats:
                patched = capture()
        hits = 2 * sum(w > 1 for _, c in pending for w in c[1:])
        fallback = 2 * sum(len(c) for _, c in pending) - hits
        require(
            stats["active"]
            and stats["restored"]
            and stats["hit"] == hits
            and stats["fallback"] == fallback,
            "held-out dispatch drift",
        )
        counts.update(hit=hits, fallback=fallback)
        require(digest(capture()) == digest(reference), "uninstalled schedule changed")

    routes = [
        dict(batch=b, limit=n, **choose(native, patched, batch=b, limit=n))
        for b in BATCHES
        for n in LIMITS
    ]
    return dict(
        native=native,
        patched=patched,
        choices=routes,
        dispatch=counts,
        inputs_sha256=digest([ids.tolist() for ids, _ in inputs.values()]),
    )


def extend(prior, bundle):
    # Rebuild and re-execute the original controls before using their code or decision.
    report = review.run(prior, replay=bundle)
    pins = dict(commit=report["plan"]["commit"], evidence_sha256=digest(report["plan"]))
    import torch

    require(torch.__version__ == delivery.gdn.TORCH, "requires CPU-only torch")
    previous = torch.get_num_threads()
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
            _, model = probe.target(Path(work), base)
            identity = probe.weights(model)
            require(
                identity == review._load(prior.parent.resolve(), prior.name)["weights_sha256"],
                "different model for prefill extension",
            )
            result = _screen(model, bundle.resolve() / "delivery", pins, torch)
            require(probe.weights(model) == identity, "changed model after extension")
    finally:
        torch.set_num_threads(previous)
    return dict(
        schema="switch-prefill-extension/v1",
        synthetic=True,
        scope="tiny_qwen3_next_cpu",
        weights_sha256=identity,
        review_sha256=digest(report),
        script_sha256=script_id("switch_prefill_extend.py"),
        deployment_permitted=False,
        performance_evidence=False,
        quality_accepted=False,
        device_requested=False,
        **result,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", type=Path, required=True)
    cli.add_argument("--review", type=Path, required=True)
    files = cli.add_mutually_exclusive_group(required=True)
    files.add_argument("--out", type=Path)
    files.add_argument("--replay", type=Path)
    args = cli.parse_args()
    require(args.out is None or not args.out.exists(), "use a new extension file")
    result = extend(args.probe, args.review)
    if args.replay:
        old = review._load(args.replay.parent.resolve(), args.replay.name)
        require(digest(old) == digest(result), "changed held-out prefill results")
    else:
        review._write(args.out, result)
    print(
        json.dumps(
            dict(
                sha256=digest(result),
                replayed=bool(args.replay),
                native=len(result["native"]),
                patched=len(result["patched"]),
                dispatch=result["dispatch"],
                outcomes={
                    k: sum(r["action"] == k for r in result["choices"])
                    for k in ("reuse_native", "review_patch", "review_gap")
                },
            )
        )
    )


if __name__ == "__main__":
    main()
