"""Private CPU worker. Load each of four independent arms once, then leave all installed."""

from contextlib import ExitStack
import hashlib
import inspect
import json
import os
from pathlib import Path
import secrets
import sys
from time import perf_counter_ns

import switch_gdn_profile as gdn
import switch_gdn_worker as worker
import switch_hybrid_study as study
import switch_state_trace as trace
from switch_adaptation import _load
from switch_qwen_cpu import _paths
from switch_trial import digest, require


def _forward(model, prompt, tokens):
    """Same boundaries as study._forward, for either four or sixteen output tokens."""
    ids, cache = prompt, None
    generated = []
    stamps = [perf_counter_ns()]
    for _ in range(len(tokens)):
        output = _paths(model, ids, cache)
        cache = output.past_key_values
        ids = output.logits[:, -1, :].argmax(-1, keepdim=True)
        stamps.append(perf_counter_ns())
        generated.append(ids)
    actual = [digest(x[0].tolist()) for x in generated]
    require(actual == tokens, "different greedy control output")
    return dict(
        stamp_ns=stamps,
        step_ns=[b - a for a, b in zip(stamps, stamps[1:])],
        tokens_sha256=digest(actual),
        events=[],
    )


def _state(model, ids, spec, case):
    from switch_state_capture import _cached, _round

    local = dict(spec, prompt_tokens=len(ids), input_sha256=digest(ids), decode_steps=15)
    steps = _round(model, list(model.model.layers), ids, local, _paths, _cached)["steps"]
    require(len(steps) == 16, "incomplete control trajectory")
    for i, step in enumerate(steps):
        trace._step(step, i, case, local, steps[i - 1] if i else None)
    return steps


def _native(model, expected_weights):
    from switch_state_capture import weights

    require(
        worker._clean()
        and not worker._changed(model, "chunk")
        and not worker._changed(model, "conv")
        and not any(
            m._forward_hooks or m._forward_pre_hooks or "forward" in vars(m)
            for m in model.modules()
        )
        and weights(model) == expected_weights,
        "non-native model, retained hooks or parameter drift",
    )


def _restart_clean(plan):
    # Neither loader is imported on restart. The job directory supplies only the plan.
    require(
        worker._clean()
        and not worker._changed_env("uninstalled")
        and "switch_gdn_delivery" not in sys.modules
        and "switch_gdn_placebo" not in sys.modules
        and all(
            built["package"] not in path
            for built in (plan["built"], plan["controls"]["placebo"])
            for path in sys.path
        ),
        "delivery still reachable on restart",
    )


def _install(stack, models, plan, stage, job):
    import switch_gdn_delivery as delivery
    import switch_gdn_placebo as placebo

    controls = plan["controls"]
    require(
        digest(delivery.verify("chunk", stage, **plan["binding"])) == digest(plan["built"])
        and digest(placebo.verify(job / "placebo", **controls["binding"]))
        == digest(controls["placebo"]),
        "control delivery does not match the reviewed templates",
    )
    saved = os.environ[worker.ENV]
    stats = {}
    try:
        for arm, model in models.items():
            active = arm in ("placebo", "patched")
            os.environ[worker.ENV] = "1" if active else "0"
            if arm in ("native", "patched"):
                context = delivery.applied("chunk", stage, model, **plan["binding"])
            else:
                context = placebo.applied(job / "placebo", model, **controls["binding"])
            stats[arm] = stack.enter_context(context)
            require(
                stats[arm]["active"] is active
                and stats[arm]["pid"] == os.getpid()
                and stats[arm]["hit"] == stats[arm]["fallback"] == 0
                and worker._changed(model, "chunk") == ([0, 2] if active else []),
                "wrong initial activation",
            )
    finally:
        os.environ[worker.ENV] = saved
    return stats


def _samples(models, stats, plan, index, references, spec, case):
    import torch
    from switch_gdn_controls import schedule
    from switch_gdn_holdout_worker import _counts

    prompts = plan["controls"]["prompts"]
    tensors = {
        key: torch.tensor([ids], device="cpu", dtype=torch.long) for key, ids in prompts.items()
    }
    answers = {k: [r["token_sha256"] for r in rows] for k, rows in references.items()}
    gates = {(key, arm) for key in prompts for arm in models}
    pending = {
        (key, outputs, block, arm)
        for key in prompts
        for outputs in (4, 16)
        for block in range(4)
        for arm in models
    }
    samples = []
    for stage, key, outputs, block, arm in schedule(plan, index):
        model = models[arm]
        active = arm in ("placebo", "patched")
        changed = worker._changed(model, "chunk")
        n = len(prompts[key])
        before = [stats[arm]["hit"], stats[arm]["fallback"]]
        hit, fallback = _counts(active, n, 1)
        expected = [before[0] + hit, before[1] + fallback]
        require(
            changed == ([0, 2] if active else [])
            and not worker._changed(model, "conv")
            and not worker._changed_env("measure"),
            "changed treatment or switch",
        )
        sample = dict(
            stage=stage,
            key=key,
            outputs=outputs,
            block=block,
            arm=arm,
            active_layers=changed,
            before=before,
        )
        if stage == "profile":
            require(outputs == 16 and block == 0 and (key, arm) in gates, "duplicate profile")
            windows = []
            with worker._observe(model, "chunk", active, windows):
                steps = _state(model, prompts[key], spec, case)
            require(
                digest(steps) == digest(references[key])
                and [(w["step"], w["layer"]) for w in windows]
                == [(s, layer) for s in range(outputs) for layer in gdn.LAYERS],
                "state drift or missing GDN windows",
            )
            gdn._phase(windows[:2], n, plan["sites"])
            gdn._phase(windows[2:], 1, plan["sites"])
            sample.update(windows=windows, reference_sha256=digest(steps))
            gates.remove((key, arm))
            if not gates:
                require(
                    sys.gettrace() is None
                    and sys.getprofile() is None
                    and not any(
                        m._forward_hooks or m._forward_pre_hooks or "forward" in vars(m)
                        for item in models.values()
                        for m in item.modules()
                    ),
                    "profiling still active before timing",
                )
        else:
            slot = (key, outputs, block, arm)
            require(stage == "timing" and not gates and slot in pending, "invalid timed control")
            pending.remove(slot)
            answer = answers[key][:outputs]
            prompt = tensors[key]
            warmup = _forward(model, prompt, answer)
            warm_counts = [stats[arm]["hit"], stats[arm]["fallback"]]
            require(warm_counts == expected, "warmup dispatch drift")
            measured = _forward(model, prompt, answer)
            sample.update(warm_counts=warm_counts, warmup=warmup, measured=measured)
            expected = [expected[0] + hit, expected[1] + fallback]
            require(prompt.tolist() == [prompts[key]], "changed timed prompt")
        after = [stats[arm]["hit"], stats[arm]["fallback"]]
        require(after == expected, "unexpected control dispatch")
        samples.append(dict(sample, after=after))
    require(not gates and not pending, "incomplete four-arm schedule")
    return samples


def execute(root, stage, job, plan, index):
    restart = index == "restart"
    require(
        (stage is None) == restart
        and (restart or (type(index) is int and 0 <= index < 4))
        and plan["kind"] == "chunk"
        and plan["scope"] == "offline"
        and plan["synthetic"] is True
        and plan["device_requested"] is plan["deployment_permitted"] is False
        and not worker._changed_env("uninstalled" if restart else "measure")
        and worker._clean(),
        "expected the isolated CPU control worker",
    )
    if restart:
        _restart_clean(plan)
        require({p.name for p in job.iterdir()} == {"plan.json"}, "unexpected restart payload")
    prompts = plan["controls"]["prompts"]
    base, spec, _ = study._source(root)
    require(
        digest(base) == digest(plan["base"])
        and type(prompts) is dict
        and {len(v) for v in prompts.values()} == {5, 63, 64}
        and all(
            type(ids) is list and all(type(t) is int and 0 <= t < spec["vocab_size"] for t in ids)
            for ids in prompts.values()
        ),
        "unknown probe or prompt set",
    )

    import torch
    from transformers.models.qwen3_next import modeling_qwen3_next as backend

    case = _load(root, "case.json")
    instances = [study._model(root, base) for _ in range(1 if restart else 4)]
    source = Path(inspect.getsourcefile(backend.Qwen3NextGatedDeltaNet))
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    require(source_hash == plan["built"]["source_sha256"], "changed decoder source")
    seen = set()
    for model in instances:
        _native(model, base["weights_sha256"])
        storage = {p.untyped_storage().data_ptr() for p in model.parameters() if p.numel()}
        require(storage and not seen.intersection(storage), "shared model parameters")
        seen.update(storage)
    common = dict(
        mode="restart" if restart else "controls",
        pid=os.getpid(),
        run_id=secrets.token_hex(32),
        plan_sha256=digest(plan),
        worker_switch=os.environ.get(worker.ENV),
        package_present=not restart,
        isolated=True,
        source_sha256=source_hash,
        weights_sha256=base["weights_sha256"],
    )
    with torch.inference_mode():
        references = {k: _state(instances[0], ids, spec, case) for k, ids in prompts.items()}
        require(
            {k: digest(steps[:4]) for k, steps in references.items()}
            == plan["controls"]["prefix_sha256"],
            "first four native states differ from the original holdout",
        )
        if restart:
            _restart_clean(plan)
            _native(instances[0], base["weights_sha256"])
            common.update(reference_sha256=digest(references))
        else:
            from switch_gdn_controls import ARMS, slots

            order = slots(index)
            require(
                set(order) == set(ARMS) and sorted(order.values()) == list(range(4)),
                "invalid model assignment",
            )
            models = {arm: instances[order[arm]] for arm in ARMS}
            with ExitStack() as stack:
                stats = _install(stack, models, plan, stage, job)
                samples = _samples(models, stats, plan, index, references, spec, case)
            after = {}
            for arm, model in models.items():
                _native(model, base["weights_sha256"])
                restored = {k: _state(model, ids, spec, case) for k, ids in prompts.items()}
                after[arm] = digest(restored)
                require(
                    stats[arm]["restored"] is True and after[arm] == digest(references),
                    "native state drift after uninstall",
                )
                _native(model, base["weights_sha256"])
            common.update(
                index=index,
                slots=order,
                references=references,
                after_sha256=after,
                samples=samples,
                stats=stats,
            )
    require(
        hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
        and os.environ.get(worker.ENV) == common["worker_switch"],
        "source or worker switch drift",
    )
    return dict(common, restored=True)


def main():
    root, stage, work, index, expected = sys.argv[1:]
    paths = [Path(p) for p in (root, work, stage) if p != "-"]
    require(
        all(not os.fspath(p).startswith(("//", "\\\\")) and not p.is_symlink() for p in paths),
        "local directories required",
    )
    job = Path(work).resolve()
    plan = _load(job, "plan.json")
    require(digest(plan) == expected, "changed control plan")
    result = execute(
        Path(root).resolve(),
        None if stage == "-" else Path(stage).resolve(),
        job,
        plan,
        index if index == "restart" else int(index),
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
