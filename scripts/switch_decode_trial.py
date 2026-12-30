"""Private CPU-only workers for greedy decoding after 16 prompt tokens."""

from contextlib import ExitStack
from itertools import accumulate
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import switch_prefill_trial as trial
from switch_prefill_review import BATCHES, delivery, probe
from switch_trial import digest, require

FAMILIES = ("distinct", "shared")
STEPS = 8
CHECK = "alignment"
MODES = (CHECK, *trial.TIMING, trial.DIAGNOSTIC)


def prompts(family, batch):
    """Two deterministic synthetic families independent of the original arithmetic IDs."""
    require(family in FAMILIES and batch in BATCHES, "unexpected prompt stratum")

    def tokens(i):
        return [v % 128 for v in bytes.fromhex(digest(["decode-v1", family, batch, i]))[:16]]

    rows = [tokens(i) for i in range(batch)]
    if family == "shared":
        for row in rows:
            row[:12] = tokens("prefix")[:12]
    return rows


def subjects():
    return {f"{family}-{b}": prompts(family, b) for family in FAMILIES for b in BATCHES}


def descriptors(plan, mode):
    if mode in trial.TIMING:
        yield from trial.paired(plan, trial.TIMING.index(mode))
    else:
        require(mode in (trial.DIAGNOSTIC, CHECK), "unexpected worker")
        seen = set()
        for cell in plan["cells"]:
            for arm in ("native", "patched"):
                key = cell["input"], arm, tuple(cell[arm])
                if key not in seen:
                    seen.add(key)
                    yield cell, None, arm


def program(cell, arm):
    active = arm in ("patched", "placebo")
    return active, cell["patched" if active else "native"]


def _oracle(model, rows, torch):
    """Generate each next ID by recomputing the full prefix without a cache."""
    ids = torch.tensor(rows, dtype=torch.long)
    for _ in range(STEPS):
        logits = probe._paths(model, ids, None).logits
        ids = torch.cat((ids, logits[:, -1].argmax(dim=-1, keepdim=True)), dim=1)
    gold = probe._paths(model, ids, None).logits
    require(torch.equal(gold[:, 15:-1].argmax(-1), ids[:, 16:]), "full-prefix greedy drift")
    return ids, gold


def _clock(model, ids, cuts, torch):
    """Use each arm's own greedy token, never feed it the oracle's next ID."""
    require(sys.getprofile() is None and sys.gettrace() is None, "instrumented CPU clock")
    cache, pieces, generated = None, [], []
    stamps = [perf_counter_ns()]
    for part in ids.split(cuts[:-STEPS], dim=1):
        output = probe._paths(model, part.contiguous(), cache)
        pieces.append(output.logits)
        cache = output.past_key_values
    stamps.append(perf_counter_ns())
    for _ in range(STEPS):
        token = output.logits[:, -1].argmax(-1, keepdim=True)
        generated.append(token)
        output = probe._paths(model, token, cache)
        pieces.append(output.logits)
        cache = output.past_key_values
        stamps.append(perf_counter_ns())
    return stamps, torch.cat(pieces, dim=1), torch.cat(generated, dim=1)


def _collect(plan, mode, stage, torch, stack):
    native, patched = trial._subjects(stack, plan, torch)
    table = subjects()
    require(digest(table) == plan["inputs_sha256"], "different decode prompts")
    gold = {k: _oracle(native, rows, torch) for k, rows in table.items()}
    answers = {k: logits.argmax(-1).tolist() for k, (_, logits) in gold.items()}
    refs = {k: {} for k in gold}
    if mode == CHECK:
        # All oracles, including intermediate KV and GDN slots, come from the unpatched model.
        for cell, _, arm in descriptors(plan, mode):
            key = cell["input"]
            for end in accumulate(cell[arm]):
                if end not in refs[key]:
                    refs[key][end] = probe._observe(native, gold[key][0][:, :end], None)[:4]
    if mode == trial.DIAGNOSTIC:
        from switch_decode_costs import profile
    package = plan["package"]
    pins = dict(commit=package["commit"], evidence_sha256=package["evidence_sha256"])
    require(digest(delivery.verify(stage, **pins)) == digest(package), "different prefill package")
    rows = []
    with delivery.applied(stage, patched, **pins) as signals:
        require(signals["active"] is True, "missing activation")
        for cell, block, arm in descriptors(plan, mode):
            active, cuts = program(cell, arm)
            model = patched if active else native
            key = cell["input"]
            ids, oracle = gold[key]
            meta = dict(
                input=key,
                limit=cell["limit"],
                block=block,
                arm=arm,
                cuts=cuts,
                answers=digest(answers[key]),
            )
            before = signals["hit"], signals["fallback"]
            if mode == CHECK:
                observation = probe._compare(model, ids, cuts, refs[key])
                meta["alignment"] = observation
            else:
                if mode == trial.DIAGNOSTIC:
                    detail, logits = profile(model, ids, cuts)
                    meta["profile"] = detail
                else:
                    stamps, logits, tokens = _clock(model, ids[:, :16], cuts, torch)
                    require(torch.equal(tokens, ids[:, 16:]), "greedy decode took different tokens")
                    meta["stamps"] = stamps
                meta.update(trial._check(logits, oracle))
            counts = [signals["hit"] - before[0], signals["fallback"] - before[1]]
            require(
                counts == list(trial.dispatch(cuts) if active else (0, 0)), "different dispatch"
            )
            rows.append(dict(**meta, dispatch=counts))
    require(
        signals["restored"]
        and all(probe.weights(m) == plan["weights_sha256"] for m in (native, patched)),
        "uninstall or weight drift",
    )
    rollback = {
        k: trial._check(probe._paths(patched, ids, None).logits, ref)
        for k, (ids, ref) in gold.items()
    }
    return dict(
        pid=os.getpid(),
        mode=mode,
        plan_sha256=digest(plan),
        threads=torch.get_num_threads(),
        answers=answers,
        activation=signals,
        rollback=rollback,
        rows=rows,
    )


def worker(plan, mode, stage):
    import torch

    require(
        mode in MODES
        and torch.__version__ == delivery.gdn.TORCH
        and torch.get_default_dtype() == torch.float32,
        "requires pinned FP32 CPU runtime",
    )
    torch.set_num_threads(1)
    with ExitStack() as stack, torch.device("cpu"), torch.inference_mode():
        return _collect(plan, mode, stage, torch, stack)


if __name__ == "__main__":
    from switch_adaptation import _load
    from switch_qwen_cpu import _write

    root, stage, mode, pin = sys.argv[1:]
    folder = Path(root).resolve()
    plan = _load(folder, "plan.json")
    require(pin == digest(plan), "different decode plan")
    _write(folder / (mode + ".json"), worker(plan, mode, Path(stage)))
