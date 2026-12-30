"""Private CPU timing and profiling processes for the reviewed prefill schedules."""

from contextlib import ExitStack
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter_ns
from types import SimpleNamespace

import switch_gdn_controls as controls
from switch_prefill_review import BATCHES, delivery, probe
from switch_trial import digest, require

TIMING = ("clock0", "clock1")
DIAGNOSTIC = "profile"
BLOCKS = len(controls.SQUARE)
ARMS = controls.ARMS


def paired(plan, worker):
    """Reuse the balanced four-arm order. Rotate cells separately from arm order."""
    for block in range(-1, BLOCKS):
        cells = sorted(plan["cells"], key=lambda c: digest([worker, block, c]))
        order = controls.SQUARE[(worker + block) % BLOCKS]
        for c in cells:
            for a in order:
                yield c, block, ARMS[a]


def probes(plan):
    """Profile each distinct implementation, batch and cut once, outside the clock workers."""
    seen = set()
    for c in plan["cells"]:
        for arm in ("native", "placebo", "patched"):
            key = c["batch"], arm != "native", tuple(c[arm])
            if key not in seen:
                seen.add(key)
                yield c, None, arm


def descriptors(plan, mode):
    if mode == DIAGNOSTIC:
        return probes(plan)
    return paired(plan, TIMING.index(mode))


def dispatch(cuts):
    hits = 2 * sum(w > 1 for w in cuts[1:])
    return hits, 2 * len(cuts) - hits


def _forward(model, ids, cuts):
    """Include input splitting, cache growth and all forwards. Score only after the clock."""
    require(sys.getprofile() is None and sys.gettrace() is None, "instrumented timing")
    cache, pieces = None, []
    start = perf_counter_ns()
    for i, ids_part in enumerate(ids.split(cuts, dim=1)):
        if i == len(cuts) - 1:
            last = perf_counter_ns()
        out = probe._paths(model, ids_part.contiguous(), cache)
        cache = out.past_key_values
        pieces.append(out.logits)
    end = perf_counter_ns()
    import torch

    return [start, last, end], torch.cat(pieces, dim=1)


def _answers(logits):
    return digest(logits.argmax(-1).tolist())


def _check(logits, ref):
    error = probe._delta(logits, ref)
    answers = _answers(logits)
    require(error <= probe.LIMIT and answers == _answers(ref), "prefill output drift")
    return dict(max_abs=error, answers=answers)


def _subjects(stack, plan, torch):
    models = []
    for _ in range(2):
        work = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        torch.random.default_generator.manual_seed(719)
        _, model = probe.target(
            work, SimpleNamespace(vocab_size=128, hidden_size=32, intermediate_size=64)
        )
        require(probe.weights(model) == plan["weights_sha256"], "different CPU subject")
        models.append(model)
    return models


def _collect(plan, mode, stage, torch):
    with ExitStack() as stack:
        native, patched = _subjects(stack, plan, torch)
        inputs = {b: (torch.arange(b * 17).reshape(b, 17) * 23 + 41) % 128 for b in BATCHES}
        require(
            digest([t.tolist() for t in inputs.values()]) == plan["inputs_sha256"],
            "different held-out IDs",
        )
        gold = {b: probe._paths(native, ids, None).logits for b, ids in inputs.items()}
        answers = {str(b): _answers(logits) for b, logits in gold.items()}
        package = plan["package"]
        pins = dict(commit=package["commit"], evidence_sha256=package["evidence_sha256"])
        require(digest(delivery.verify(stage, **pins)) == digest(package), "wrong prefill package")
        rows = []
        if mode == DIAGNOSTIC:
            from switch_prefill_costs import profile
        with delivery.applied(stage, patched, **pins) as signals:
            require(signals["active"] is True, "missing activation")
            for c, block, arm in descriptors(plan, mode):
                b, cuts = c["batch"], c[arm]
                model = native if arm in ("native", "repeat") else patched
                ids = inputs[b]
                meta = dict(batch=b, limit=c["limit"], block=block, arm=arm, cuts=cuts)
                before = signals["hit"], signals["fallback"]
                if mode == DIAGNOSTIC:
                    detail, logits = profile(model, ids, cuts)
                    meta["profile"] = detail
                else:
                    stamps, logits = _forward(model, ids, cuts)
                    meta["stamps"] = stamps
                counts = signals["hit"] - before[0], signals["fallback"] - before[1]
                require(
                    counts == (dispatch(cuts) if model is patched else (0, 0)),
                    "incorrect per-trial dispatch",
                )
                rows.append(dict(**meta, dispatch=list(counts), **_check(logits, gold[b])))
        require(
            signals["restored"]
            and all(probe.weights(m) == plan["weights_sha256"] for m in (native, patched)),
            "failed uninstall or changed weights",
        )
        for b, ids in inputs.items():
            _check(probe._paths(patched, ids, None).logits, gold[b])
        return dict(
            pid=os.getpid(),
            plan_sha256=digest(plan),
            mode=mode,
            answers=answers,
            rows=rows,
            activation=signals,
            threads=torch.get_num_threads(),
        )


def worker(plan, mode, stage):
    import torch

    require(
        mode in (*TIMING, DIAGNOSTIC) and torch.__version__ == delivery.gdn.TORCH,
        "invalid CPU worker",
    )
    torch.set_num_threads(1)
    with torch.device("cpu"), torch.inference_mode():
        return _collect(plan, mode, stage, torch)


if __name__ == "__main__":
    from switch_adaptation import _load
    from switch_qwen_cpu import _write

    root, stage, mode, pin = sys.argv[1:]
    folder = Path(root).resolve()
    material = _load(folder, "plan.json")
    require(pin == digest(material), "different timing plan")
    _write(folder / (mode + ".json"), worker(material, mode, Path(stage)))
