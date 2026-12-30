"""Private CPU process for the prefill-state review. No worker starts on import."""

from itertools import accumulate
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import switch_prefill_probe as probe
from switch_trial import digest, require

BATCHES = (1, 5, 8, 16)
ARMS = {
    "neither": ("conv_states", "recurrent_states"),
    "conv_only": ("recurrent_states",),
    "recurrent_only": ("conv_states",),
    "both": (),
}


def _ablate(model, ids, reference, native):
    """Zero selected histories on fresh *test* caches, never via a runtime switch."""
    rows = {}
    logits, _, layers, saved = reference
    for name, discard in ARMS.items():
        cache = probe._observe(model, ids[:, :8], None)[-1]
        for field in discard:
            for index in (0, 2):
                getattr(cache, field)[index].zero_()
        out, _, hidden, states, _ = probe._observe(model, ids[:, 8:16], cache)
        require(saved.keys() == states.keys() and len(layers) == len(hidden) == 3, "missing state")
        changes = int((out.argmax(-1) != logits[:, 8:].argmax(-1)).sum().item())
        rows[name] = dict(
            layer_max_abs=[probe._delta(x, y[:, 8:]) for x, y in zip(hidden, layers)],
            cache_max_abs={k: probe._delta(v, saved[k]) for k, v in states.items()},
            max_logit_delta=probe._delta(out, logits[:, 8:]),
            native_logit_delta=probe._delta(out, native),
            top1_changes=changes,
        )
    return rows


def _check_model(model, stage, pins, enabled):
    import torch

    import switch_prefill_delivery as delivery

    original = probe.weights(model)
    fixtures = {}
    for batch in BATCHES:
        ids = (torch.arange(batch * 17).reshape(batch, 17) * 13 + 7) % 128
        # The oracle and the failing second block are both captured with no plugin.
        ends = sorted({n for cuts in probe.CUTS for n in accumulate(cuts)})
        refs = {n: probe._observe(model, ids[:, :n], None)[:4] for n in ends}
        cache = probe._observe(model, ids[:, :8], None)[-1]
        native = probe._observe(model, ids[:, 8:16], cache)[0]
        fixtures[batch] = (ids, refs, native)

    def evaluate():
        return [
            probe._compare(model, ids, cuts, refs)
            for ids, refs, _ in fixtures.values()
            for cuts in probe.CUTS
        ]

    with delivery.applied(stage, model, **pins) as stats:
        require(stats["active"] is enabled, "different prefill switch")
        rows = evaluate()
        ablation = {}
        if enabled:
            for batch, (ids, refs, native) in fixtures.items():
                ablation[str(batch)] = _ablate(model, ids, refs[16], native)
        require(probe.weights(model) == original, "weights changed during prefill")
    restored = evaluate()
    require(probe.weights(model) == original, "weights changed after prefill")
    return dict(
        pid=os.getpid(),
        weights_sha256=original,
        rows=rows,
        ablation=ablation,
        activation=stats,
        restored_sha256=digest(restored),
    )


def worker(mode, stage, pins):
    if mode in ("native", "restart"):
        result = probe.run()
        require(
            stage == "-"
            and "switch_prefill_delivery" not in sys.modules
            and "switch_prefill_runtime" not in sys.modules
            and not any(n.startswith("mst_prefill_") for n in sys.modules),
            "expected clean native process",
        )
        return dict(pid=os.getpid(), probe_sha256=digest(result), package_loaded=False)
    require(mode in ("disabled", "enabled"), "unknown worker")
    import torch

    require(torch.__version__ == "2.8.0+cpu", "requires pinned CPU worker")
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as work, torch.device("cpu"), torch.inference_mode():
        torch.random.default_generator.manual_seed(719)
        base = SimpleNamespace(vocab_size=128, hidden_size=32, intermediate_size=64)
        _, model = probe.target(Path(work), base)
        return _check_model(model, Path(stage), pins, mode == "enabled")


if __name__ == "__main__":
    mode, stage, evidence, commit = sys.argv[1:]
    result = worker(mode, stage, dict(evidence_sha256=evidence, commit=commit))
    print(json.dumps(result, allow_nan=False))
