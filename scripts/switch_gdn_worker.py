"""Private CPU subprocess for single-treatment GDN lifecycle and paired runs."""

from contextlib import contextmanager, ExitStack, nullcontext
import hashlib
import inspect
import json
import os
from pathlib import Path
import secrets
import sys

import switch_gdn_compare as compare
import switch_gdn_profile as gdn
import switch_hybrid_study as study
from switch_adaptation import _load
from switch_qwen_cpu import _paths
from switch_trial import digest, require

ENV = "MST_GDN_PATCH_ENABLE"


def _blocks(model):
    return [model.model.layers[i].linear_attn for i in gdn.LAYERS]


def _changed(model, kind):
    from transformers.models.qwen3_next import modeling_qwen3_next as backend

    name = compare.TARGETS[kind][1]
    return [
        block.layer_idx
        for block in _blocks(model)
        if getattr(block, name) is not getattr(backend, "torch_" + name)
    ]


def _clean():
    return not any(name.startswith("mst_gdn_") for name in sys.modules)


@contextmanager
def _arm(plan, stage, model, mode):
    kind = plan["kind"]
    require(not _changed(model, kind) and _clean(), "unclean GDN control")
    if mode in ("enabled", "disabled"):
        from switch_gdn_delivery import applied

        guard = applied(kind, stage, model, **plan["binding"])
    else:
        guard = nullcontext(
            dict(pid=os.getpid(), active=False, restored=True, hit=0, fallback=0, events=[])
        )
    with guard as stats:
        actual = _changed(model, kind)
        require(actual == ([0, 2] if mode == "enabled" else []), "wrong layer activation")
        yield stats, actual
    require(
        not _changed(model, kind) and _clean() and stats["restored"] is True,
        "GDN method or module restoration failed",
    )


@contextmanager
def _observe(model, kind, active, windows):
    """Same GDN event layout as the original capture. Allow only the bound target."""
    from transformers.models.qwen3_next import modeling_qwen3_next as backend

    target = compare.TARGETS[kind][1]
    with ExitStack() as stack:
        for i, block in zip(gdn.LAYERS, _blocks(model)):
            require(
                type(block) is backend.Qwen3NextGatedDeltaNet
                and block.layer_idx == i
                and "forward" not in vars(block)
                and gdn.ORDERING not in vars(block),
                "untrusted GDN block",
            )
            pending = []
            for key, owner in gdn.MODULES.items():
                module = getattr(block, key)
                require(
                    type(module).__name__ == owner and "forward" not in vars(module),
                    "changed GDN child",
                )
                stack.enter_context(
                    gdn._bind(module, "forward", gdn._child(module.forward, key, pending))
                )
            for key in (gdn.ORDERING, gdn.CHUNK, gdn.RECURRENT, gdn.UPDATE):
                fn = getattr(block, key)
                if key != gdn.ORDERING:
                    require(
                        (fn is not getattr(backend, "torch_" + key)) == (active and key == target),
                        "foreign callable in profile",
                    )
                stack.enter_context(gdn._bind(block, key, gdn._child(fn, key, pending)))
            stack.enter_context(
                gdn._bind(block, "forward", gdn._parent(block.forward, i, pending, windows))
            )
        yield


def execute(root, stage, plan, mode, controls_hash):
    from transformers.models.qwen3_next import modeling_qwen3_next as backend
    import torch
    from switch_state_capture import _cached, _round, weights

    uninstalled = mode == "uninstalled"
    require(
        mode in (*compare.MODES, "measure")
        and (stage is None) == uninstalled
        and not _changed_env(mode)
        and _clean(),
        "unexpected worker mode or switch",
    )
    if uninstalled:
        require(
            "switch_gdn_delivery" not in sys.modules
            and all(plan["built"]["package"] not in path for path in sys.path),
            "package still reachable through launcher",
        )
    else:
        from switch_gdn_delivery import verify

        require(
            digest(verify(plan["kind"], stage, **plan["binding"])) == digest(plan["built"]),
            "staged delivery does not match signed-off inputs",
        )
    base, spec, gold = study._source(root)
    require(digest(base) == digest(plan["base"]), "input study changed")
    model = study._model(root, base)
    source = Path(inspect.getsourcefile(backend.Qwen3NextGatedDeltaNet))
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    require(source_hash == plan["built"]["source_sha256"], "modeling source changed")
    tokens = [step["token_sha256"] for step in gold]
    prompt = torch.tensor([study.PROMPT], device="cpu", dtype=torch.long)
    layers = list(model.model.layers)

    def state(case=None):
        ids, local = study.PROMPT, spec
        if case is not None:
            n = case["length"]
            ids = (study.PROMPT * (1 + n // 5))[:n]
            local = dict(
                spec, prompt_tokens=n, input_sha256=digest(ids), decode_steps=case["decode_steps"]
            )
        steps = _round(model, layers, ids, local, _paths, _cached)["steps"]
        if case is None:
            require(digest(steps) == digest(gold), "model state, greedy output or cache drift")
        return steps

    common = dict(
        mode=mode,
        pid=os.getpid(),
        run_id=secrets.token_hex(32),
        worker_switch=os.environ.get(ENV),
        package_present=not uninstalled,
        isolated=True,
        plan_sha256=digest(plan),
        source_sha256=source_hash,
    )
    with torch.inference_mode():
        if mode != "measure":
            with _arm(plan, stage, model, mode) as (stats, activated):
                common.update(
                    reference_sha256=digest(state()), stats=stats, active_layers=activated
                )
            common["after_sha256"] = digest(state())
            rows = []
            for case in plan["boundary"]:
                native = digest(state(case))
                with _arm(plan, stage, model, mode) as (dispatch, _):
                    actual = state(case)
                restored = digest(state(case))
                require(native == digest(actual) == restored, "changed state on boundary length")
                rows.append(
                    dict(
                        case=case,
                        native=native,
                        actual=digest(actual),
                        restored=restored,
                        first_step=digest(actual[0]),
                        stats=dispatch,
                    )
                )
            common["boundary"] = rows
        else:
            require(controls_hash and len(controls_hash) == 64, "missing lifecycle evidence")
            common.update(reference_sha256=digest(state()), controls_sha256=controls_hash)
            samples = []
            for step, pair, arm in compare.schedule():
                active = arm == "patched"
                with _arm(plan, stage, model, "enabled" if active else "native") as (
                    stats,
                    activated,
                ):
                    warm = study._forward(model, prompt, False, tokens)
                    current = [stats["hit"], stats["fallback"]]
                    hits = compare.TARGETS[plan["kind"]][2]
                    require(
                        current == [hits if active else 0, 0],
                        "no warmup hit or unexpected fallback",
                    )
                    sample = dict(
                        stage=step,
                        pair=pair,
                        arm=arm,
                        active_layers=activated,
                        warmup=warm,
                        warm_counts=current,
                        stats=stats,
                    )
                    if step == "timing":
                        sample["measured"] = study._forward(model, prompt, False, tokens)
                    else:
                        windows = []
                        with _observe(model, plan["kind"], active, windows):
                            sample.update(reference_sha256=digest(state()), windows=windows)
                    require(
                        stats["hit"] == (hits * 2 if active else 0) and stats["fallback"] == 0,
                        "timed calls bypassed the selected kernel",
                    )
                require(
                    weights(model) == base["weights_sha256"] and prompt.tolist() == [study.PROMPT],
                    "different input or weights",
                )
                samples.append(sample)
            common.update(after_sha256=digest(state()), samples=samples)
    require(
        not _changed(model, plan["kind"])
        and _clean()
        and hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
        and weights(model) == base["weights_sha256"],
        "worker did not restore native state",
    )
    return dict(common, weights_sha256=base["weights_sha256"], restored=True)


def _changed_env(mode):
    expected = None if mode == "uninstalled" else "0" if mode == "disabled" else "1"
    return os.environ.get(ENV) != expected or os.environ.get("MST_GATE_PATCH_ENABLE") == "1"


def main():
    root, folder, stage, mode, plan_sha = sys.argv[1:]
    job = Path(folder).resolve()
    plan = _load(job, "plan.json")
    require(digest(plan) == plan_sha, "different worker request")
    controls = None
    if mode == "measure":
        checked = _load(job, "controls.json")
        compare.check_controls(checked, plan)
        controls = digest(checked)
    result = execute(
        Path(root).resolve(), None if stage == "-" else Path(stage).resolve(), plan, mode, controls
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
