"""Isolated CPU worker for new prompts and the previously screened chunk archive."""

import hashlib
import inspect
import json
import os
from pathlib import Path
import secrets
import sys

import switch_gdn_compare as compare
import switch_gdn_profile as gdn
import switch_gdn_worker as worker
import switch_hybrid_study as study
import switch_state_trace as trace
from switch_adaptation import _load
from switch_gdn_delivery import verify
from switch_qwen_cpu import _paths
from switch_trial import digest, require


def _counts(active, length, calls):
    if not active:
        return [0, 0]
    return [2 * calls, 0] if length < 64 else [0, 2 * calls]


def execute(root, stage, plan, index):
    from switch_gdn_validation import schedule

    require(
        type(index) is int
        and index in (0, 1, 2)
        and plan["kind"] == "chunk"
        and plan["scope"] == "offline"
        and plan["synthetic"] is True
        and plan["deployment_permitted"] is plan["device_requested"] is False
        and not worker._changed_env("measure")
        and worker._clean(),
        "expected the isolated CPU chunk holdout",
    )
    previous = {k: v for k, v in plan.items() if k != "holdout"}
    require(
        digest(previous) == digest(_load(stage.parent, "plan.json"))
        and digest(verify("chunk", stage, **plan["binding"])) == digest(plan["built"]),
        "different prior trial or delivery",
    )
    base, spec, _ = study._source(root)
    require(digest(base) == digest(plan["base"]), "different tiny CPU probe")
    prompts = plan["holdout"]["prompts"]
    require(
        type(prompts) is dict
        and prompts
        and all(
            type(ids) is list
            and 2 <= len(ids) <= 125
            and all(type(token) is int and 0 <= token < spec["vocab_size"] for token in ids)
            for ids in prompts.values()
        )
        and len({digest(ids) for ids in prompts.values()}) == len(prompts)
        and study.PROMPT not in prompts.values(),
        "missing, duplicate or invalid holdout prompt",
    )

    import torch
    from transformers.models.qwen3_next import modeling_qwen3_next as backend
    from switch_state_capture import _cached, _round, weights

    case = _load(root, "case.json")
    model = study._model(root, base)
    source = Path(inspect.getsourcefile(backend.Qwen3NextGatedDeltaNet))
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    require(source_hash == plan["built"]["source_sha256"], "changed model implementation")
    layers = list(model.model.layers)
    tensors = {
        key: torch.tensor([ids], device="cpu", dtype=torch.long) for key, ids in prompts.items()
    }

    def state(key):
        ids = prompts[key]
        local = dict(spec, prompt_tokens=len(ids), input_sha256=digest(ids), decode_steps=3)
        steps = _round(model, layers, ids, local, _paths, _cached)["steps"]
        require(len(steps) == 4, "incomplete greedy trajectory")
        for i, step in enumerate(steps):
            trace._step(step, i, case, local, steps[i - 1] if i else None)
        return steps

    def restored():
        require(
            worker._clean()
            and not worker._changed(model, "chunk")
            and not worker._changed(model, "conv")
            and not worker._changed_env("measure")
            and not any(
                m._forward_hooks or m._forward_pre_hooks or "forward" in vars(m)
                for m in model.modules()
            )
            and weights(model) == base["weights_sha256"],
            "changed weights, worker switch or instrumentation left installed",
        )

    pid = os.getpid()
    samples = []
    gates = {(key, arm) for key in prompts for arm in study.ARMS}
    with torch.inference_mode():
        restored()
        references = {key: state(key) for key in prompts}
        tokens = {key: [s["token_sha256"] for s in steps] for key, steps in references.items()}
        for phase, key, pair, arm in schedule(plan, index):
            require(key in prompts and arm in study.ARMS, "unknown prompt or arm")
            active = arm == "patched"
            n = len(prompts[key])
            if phase == "profile":
                require(pair == 0 and (key, arm) in gates, "duplicate profile sample")
            else:
                require(phase == "timing" and not gates, "timing before both state gates")
            with worker._arm(plan, stage, model, "enabled" if active else "native") as (
                stats,
                actual,
            ):
                sample = dict(
                    stage=phase, pair=pair, arm=arm, key=key, active_layers=actual, stats=stats
                )
                if phase == "profile":
                    windows = []
                    with worker._observe(model, "chunk", active, windows):
                        steps = state(key)
                    require(digest(steps) == digest(references[key]), "holdout state drift")
                    require(
                        [(w["step"], w["layer"]) for w in windows]
                        == [(s, layer) for s in range(4) for layer in gdn.LAYERS],
                        "missing or reordered GDN layers",
                    )
                    gdn._phase(windows[:2], n, plan["sites"])
                    gdn._phase(windows[2:], 1, plan["sites"])
                    sample.update(windows=windows, reference_sha256=digest(steps))
                else:
                    # The prior profiling context has exited. No hooks, state
                    # fingerprints, package loading or validation inside either clock.
                    prompt = tensors[key]
                    warmup = study._forward(model, prompt, False, tokens[key])
                    warm_counts = [stats["hit"], stats["fallback"]]
                    require(warm_counts == _counts(active, n, 1), "unexpected warmup dispatch")
                    measured = study._forward(model, prompt, False, tokens[key])
                    sample.update(warm_counts=warm_counts, warmup=warmup, measured=measured)
            hit, fallback = _counts(active, n, 1 if phase == "profile" else 2)
            compare.counter(stats, "chunk", active, pid, plan["built"], hit, fallback)
            require(tensors[key].tolist() == [prompts[key]], "changed holdout prompt")
            restored()
            if phase == "profile":
                gates.remove((key, arm))
            samples.append(sample)
        require(not gates, "incomplete profile controls")
        after = {key: state(key) for key in prompts}
        restored()
    require(
        digest(references) == digest(after)
        and hashlib.sha256(source.read_bytes()).hexdigest() == source_hash,
        "native trajectory or source drift after rollback",
    )
    return dict(
        mode="holdout",
        index=index,
        pid=pid,
        run_id=secrets.token_hex(32),
        plan_sha256=digest(plan),
        worker_switch=os.environ.get(worker.ENV),
        package_present=True,
        isolated=True,
        source_sha256=source_hash,
        weights_sha256=base["weights_sha256"],
        restored=True,
        references=references,
        after_sha256=digest(after),
        samples=samples,
    )


def main():
    root, stage, work, index, expected = sys.argv[1:]
    paths = [Path(p) for p in (root, stage, work)]
    require(
        all(not os.fspath(p).startswith(("//", "\\\\")) and not p.is_symlink() for p in paths),
        "local directories required",
    )
    probe, delivery, job = [p.resolve() for p in paths]
    plan = _load(job, "plan.json")
    require(digest(plan) == expected, "different holdout request")
    result = execute(probe, delivery, plan, int(index))
    print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
