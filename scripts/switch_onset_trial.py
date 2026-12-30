"""Private CPU workers for immediate and crossed first-step comparisons."""

from contextlib import ExitStack
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import switch_decode_trial as decode
import switch_onset_cache as cache
import switch_onset_metrics as factorial
from switch_prefill_review import delivery, probe
from switch_trial import digest, require

trial = decode.trial
DIRECT = ("direct0", "direct1")
CROSS = ("cross0", "cross1")
PROFILE = "cache"
MODES = (decode.CHECK, PROFILE, *DIRECT, *CROSS)


def alignment_plan(plan):
    """Reuse the pinned hidden, KV, convolution and recurrent-state checker."""
    return dict(
        plan, cells=[dict(c, patched=c[k]) for c in plan["cells"] for k in ("patched", "tail")]
    )


def descriptors(plan, mode):
    if mode == PROFILE:
        for c in plan["cells"]:
            for arm in factorial.ARMS:
                yield c, None, arm
        return
    direct = mode in DIRECT
    pid = (DIRECT if direct else CROSS).index(mode)
    arms = trial.ARMS if direct else factorial.ARMS
    for block in range(-1, 8):
        square = trial.controls.SQUARE[(pid + block) % 4]
        for c in sorted(plan["cells"], key=lambda cell: digest([mode, block, cell])):
            for col in square:
                yield c, block, arms[col]


def program(c, arm):
    key = {"native": "native", "repeat": "native", "placebo": "tail", "patched": "patched"}[arm]
    return key != "native", c[key]


def _prefix(model, ids, cuts):
    state = None
    logits = []
    for part in ids.split(cuts[:-8], dim=1):
        output = probe._paths(model, part.contiguous(), state)
        state = output.past_key_values
        logits.append(output.logits)
    return state, logits


def _direct(model, ids, cuts, torch):
    """No copies, hooks or external comparisons between prefill and decode."""
    pieces, generated = [], []
    state = None
    stamps = [perf_counter_ns()]
    for index, part in enumerate(ids.split(cuts[:-8], dim=1)):
        if index == len(cuts) - 9:
            tail = perf_counter_ns()
        output = probe._paths(model, part.contiguous(), state)
        pieces.append(output.logits)
        state = output.past_key_values
    stamps.append(perf_counter_ns())
    for i in range(8):
        token = output.logits[:, -1].argmax(-1, keepdim=True)
        if i == 0:
            selected = perf_counter_ns()
        generated.append(token)
        output = probe._paths(model, token, state)
        pieces.append(output.logits)
        state = output.past_key_values
        stamps.append(perf_counter_ns())
    return (
        dict(stamps=stamps, tail=tail, selected=selected),
        torch.cat(pieces, 1),
        torch.cat(generated, 1),
    )


def _states(models, plan, gold, torch):
    # Build exactly once per condition and source. No source cache enters a measured call.
    seeds = {}
    for c in plan["cells"]:
        key = c["input"]
        ids, ref = gold[key]
        for origin, kind in (("n", "native"), ("p", "patched")):
            state, logits = _prefix(models[origin], ids[:, :16], c[kind])
            trial._check(torch.cat(logits, 1), ref[:, :16])
            seeds[key, c["limit"], origin] = (state, cache.fingerprint(state))
    return seeds


def _cross(model, token, seed, profile):
    original, snapshot = seed
    state = cache.fork_cache(original)
    require(cache.fingerprint(state) == snapshot, "unequal copy at prefix 16")
    if profile:
        detail, logits = cache.profile(model, token, state)
        meta = dict(profile=detail)
    else:
        start = perf_counter_ns()
        out = probe._paths(model, token, state)
        end = perf_counter_ns()
        require(out.past_key_values is state, "replaced cache object")
        meta = dict(stamps=[start, end])
        logits = out.logits
    meta.update(before=digest(snapshot), after=digest(cache.fingerprint(state)))
    require(cache.fingerprint(original) == snapshot, "source cache mutated")
    return meta, logits


def worker(plan, mode, stage):
    if mode == decode.CHECK:
        return decode.worker(alignment_plan(plan), mode, stage)
    import torch

    require(
        mode in MODES
        and torch.__version__ == delivery.gdn.TORCH
        and torch.get_default_dtype() == torch.float32
        and sys.getprofile() is None
        and sys.gettrace() is None,
        "expected uninstrumented pinned CPU",
    )
    torch.set_num_threads(1)
    with ExitStack() as stack, torch.device("cpu"), torch.inference_mode():
        native, patched = trial._subjects(stack, plan, torch)
        models = {"n": native, "p": patched}
        table = decode.subjects()
        require(digest(table) == plan["inputs_sha256"], "different decode prompts")
        gold = {k: decode._oracle(native, rows, torch) for k, rows in table.items()}
        answers = {k: logits.argmax(-1).tolist() for k, (_, logits) in gold.items()}
        package = plan["package"]
        pins = dict(commit=package["commit"], evidence_sha256=package["evidence_sha256"])
        require(
            digest(delivery.verify(stage, **pins)) == digest(package), "different component archive"
        )
        rows = []
        with delivery.applied(stage, patched, **pins) as signals:
            require(signals["active"] is True, "missing activation")
            if mode not in DIRECT:
                seeds = _states(models, plan, gold, torch)
            for cell, block, arm in descriptors(plan, mode):
                key, n = cell["input"], cell["limit"]
                ids, oracle = gold[key]
                before = signals["hit"], signals["fallback"]
                if mode in DIRECT:
                    active, cuts = program(cell, arm)
                    meta, logits, tokens = _direct(
                        patched if active else native, ids[:, :16], cuts, torch
                    )
                    require(torch.equal(tokens, ids[:, 16:]), "greedy token drift")
                    meta.update(cuts=cuts, **trial._check(logits, oracle))
                else:
                    token = ids[:, 16:17].contiguous()
                    meta, logits = _cross(
                        models[arm[1]], token, seeds[key, n, arm[0]], mode == PROFILE
                    )
                    require(torch.equal(token, ids[:, 16:17]), "different forced token")
                    meta.update(
                        token=digest(token.tolist()), **trial._check(logits, oracle[:, 16:17])
                    )
                counts = [signals["hit"] - before[0], signals["fallback"] - before[1]]
                rows.append(dict(input=key, limit=n, block=block, arm=arm, dispatch=counts, **meta))
        require(
            signals["restored"]
            and all(probe.weights(m) == plan["weights_sha256"] for m in models.values()),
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


if __name__ == "__main__":
    from switch_adaptation import _load
    from switch_qwen_cpu import _write

    root, stage, mode, pin = sys.argv[1:]
    folder = Path(root).resolve()
    plan = _load(folder, "plan.json")
    require(pin == digest(plan), "different first-step plan")
    _write(folder / (mode + ".json"), worker(plan, mode, Path(stage)))
