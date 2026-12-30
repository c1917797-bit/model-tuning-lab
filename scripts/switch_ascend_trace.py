"""Collect paired logical state traces on an authorized, isolated decoder or V1 TP group."""

from copy import deepcopy
import json
from pathlib import Path
import secrets

import switch_adaptation as adaptation
import switch_ascend_state as state
import switch_ascend_trace_worker as worker
import switch_ascend_trace_driver as driver
import switch_state_trace as contract
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha


def _save(root, name, obj):
    data = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    require(0 < len(data) <= 16 * 1024**2, "oversized state review artifact")
    with (root / name).open("xb") as file:
        file.write(data)


def _identity(session, permit):
    import torch

    device = session["device"]
    require(
        isinstance(device, torch.device) and device.type == "npu" and type(device.index) is int,
        "service traces require an actual NPU worker",
    )
    model = session["model"]
    params = list(model.parameters())
    require(
        params
        and all(p.device == device for p in params)
        and session["runtime_sha256"] == permit["runtime_sha256"]
        and session["weights_sha256"] == permit["weights_sha256"]
        and session["binding_sha256"] == permit["binding_sha256"]
        and session["arm"] == permit["arm"]
        and session["fresh"] is True
        and session["released"] is False
        and bound_sha(session["activation_sha256"])
        and callable(session["drive"]),
        "wrong model, activation or service session",
    )
    return digest([session["activation_sha256"], str(device), session["request_id"]])


def _observe(session, permit, ticket):
    import torch

    before = _identity(session, permit)
    work = ticket["integration_request"]
    spec = work["state_probe"]
    probe = worker.Observer(
        session["model"],
        session["modules"],
        session["reader"],
        spec=spec,
        prompt_ids=ticket["prompt_ids"],
        request_id=session["request_id"],
        device=session["device"],
    )
    with torch.inference_mode():
        probe.install()
        try:
            for i, sample in enumerate(
                session["drive"](list(ticket["prompt_ids"]), spec["decode_steps"])
            ):
                require(sample["request_id"] == probe.request_id, "mixed sampled requests")
                probe.sample(sample["token_id"])
                contract._step(
                    probe.steps[i], i, ticket["case"], spec, probe.steps[i - 1] if i else None
                )
        finally:
            result = probe.release()
    require(
        _identity(session, permit) == before
        and result["worker_sha256"] == permit["worker_sha256"]
        and result["scope"] == "device_capture"
        and result["released"]
        and result["complete"],
        "incomplete, changed or non-device observation",
    )
    return result


def collect(folder, ticket, *, ticket_sha256, runtime_sha256, author, authorize, activate):
    """The trusted host supplies real runtime ownership, one-step sampling and cache access."""
    ticket = deepcopy(ticket)
    require(
        digest(ticket) == ticket_sha256
        and bound_sha(ticket_sha256)
        and ticket["schema"] == state.SCHEMA
        and ticket["action"] == "review_integration"
        and ticket["required_scope"] == "service"
        and ticket["service_evidence"] is False
        and ticket["device_requested"] is False
        and ticket["deployment_permitted"] is False
        and bound_sha(runtime_sha256)
        and ticket["phase"] in ("quote", "screen")
        and ticket["expected_runtime_sha256"]
        == (runtime_sha256 if ticket["phase"] == "screen" else None)
        and callable(authorize)
        and callable(activate),
        "need the pinned service ticket, runtime and independent scheduler",
    )
    case, work = ticket["case"], ticket["integration_request"]
    state.require_service_data(case)
    spec = work["state_probe"]
    cfg = case["baseline"]
    require(
        type(cfg["tp"]) is int
        and 1 <= cfg["tp"] <= case["hardware"]["devices"]
        and all(type(cfg[k]) is int and cfg[k] == 1 for k in ("pp", "dp"))
        and all(cfg[k] == 0 for k in ("graph", "mtp", "prefix_cache"))
        and (not case.get("chunked_prefill", True) or cfg["prefill_chunk"] >= spec["prompt_tokens"])
        and cfg["max_num_batched_tokens"] >= spec["prompt_tokens"]
        and digest(work) == ticket["request_sha256"]
        and digest(ticket["prompt_ids"]) == spec["input_sha256"]
        and spec["weights_sha256"] == case["checkpoints"]["target"]["weights_sha256"]
        and digest(ticket["state_probe"]) == digest(case["state_probe"]),
        "need one eager, unsplit, uncached target probe on a single TP group",
    )
    paged = cfg["tp"] > 1
    layout = driver.shards.make_layout(case)
    pins = driver.rpc.pins()
    root = Path(folder).absolute()
    require(
        root.is_dir() and root.resolve() == root and not root.is_symlink(),
        "private local review directory required",
    )
    names = ["service-observation.json", "first-difference.json", "result.json", "review.json"]
    names.extend(a + b for a in ("native", "adapted") for b in (".trace.json", ".json"))
    require(
        all(not (root / name).exists() and not (root / name).is_symlink() for name in names),
        "use an empty evidence directory with reviewed bindings",
    )
    bindings = adaptation._load(root, "bindings.json")
    adaptation.preflight(root, work, case, bindings)
    pin = worker.code_pin()
    require(pin == script_id("switch_ascend_trace_worker.py"), "different observer code")
    producer = digest(
        [
            script_id("switch_ascend_trace.py"),
            pin,
            script_id("switch_ascend_trace_driver.py"),
            pins,
            layout,
            paged,
        ]
    )
    binding = digest([bindings["active"], bindings["checks"]])
    seen, activations, requests, releases = set(), set(), set(), set()
    exits, traces = [], []
    for arm in ("native", "adapted"):
        doc = dict(
            schema=contract.PAGED_SCHEMA if paged else "switch-state-trace/v1",
            scope="service",
            arm=arm,
            producer_sha256=producer,
            runtime_sha256=runtime_sha256,
            request_sha256=ticket["request_sha256"],
            input_sha256=spec["input_sha256"],
            weights_sha256=spec["weights_sha256"],
            runs=[],
        )
        if arm == "adapted":
            doc["binding_sha256"] = binding
        for index in range(spec["repeats"]):
            permit = dict(
                action="service_state_probe",
                arm=arm,
                index=index,
                nonce=secrets.token_hex(32),
                ticket_sha256=ticket_sha256,
                runtime_sha256=runtime_sha256,
                weights_sha256=spec["weights_sha256"],
                worker_sha256=pin,
                tp=cfg["tp"],
                layout_sha256=digest(layout),
                pins=deepcopy(pins),
                producer_sha256=producer,
                binding_sha256=doc.get("binding_sha256"),
            )
            require(authorize(deepcopy(permit)) == digest(permit), "state capture not authorized")
            with activate(arm, deepcopy(permit)) as session:
                activation = session["activation_sha256"]
                key = session["request_id"]
                require(
                    activation not in activations and key not in requests,
                    "reused service activation",
                )
                if paged:
                    require("engine" in session, "TP state needs the metered V1 engine")
                    result = driver.observe(session, permit, ticket)
                else:
                    result = _observe(session, permit, ticket)
                activations.add(activation)
                requests.add(key)
            require(
                session["released"] is True
                and session["activation_sha256"] == activation
                and bound_sha(session["release_sha256"])
                and session["release_sha256"] not in releases | activations,
                "service activation not released",
            )
            releases.add(session["release_sha256"])
            doc["runs"].append(dict(run_id=result["run_id"], steps=result.pop("steps")))
            exits.append(
                dict(
                    permit_sha256=digest(permit),
                    run_sha256=digest(doc["runs"][-1]),
                    activation_sha256=activation,
                    release_sha256=session["release_sha256"],
                    observation=result,
                )
            )
        if paged:
            doc["rank_proof_sha256"] = digest([ticket_sha256, exits[-spec["repeats"] :]])
        summary = contract.summarize(doc, work, case, arm, binding, seen)
        _save(root, arm + ".trace.json", doc)
        _save(root, arm + ".json", summary)
        traces.append(doc)
    observation = dict(ticket_sha256=ticket_sha256, exits=exits)
    _save(root, "service-observation.json", observation)
    mismatch = contract.difference(*(doc["runs"][0]["steps"] for doc in traces))
    if mismatch:
        _save(
            root, "first-difference.json", dict(**mismatch, request_sha256=ticket["request_sha256"])
        )
        raise ValueError(f"first adapted state mismatch {mismatch}")
    return dict(
        adaptation.prepare(root, work, case, author), observation_sha256=digest(observation)
    )
