"""An independently priced, deterministic gate before a local compute patch is timed."""

from copy import deepcopy
import os
from pathlib import Path
import secrets
import sys
import time

import switch_ascend_trace_driver as driver
import switch_ascend_trace_host as trace
from switch_ascend_lease import Meter, _flush, _private, _publish
import switch_patch_activation as activation
import switch_patch_parity as parity
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha

ARMS = ("disabled", "enabled", "restarted")
host = trace.host


def prepare(
    target,
    *,
    case,
    config,
    chunked_prefill,
    patch_sha256,
    image,
    archive_sha256,
    hardware_sha256,
    physical,
    visible,
    resources,
    timeout_s=300,
    prompt_ids=None,
):
    """Freeze actual checkpoint, short probe, effective treatment and exclusive TP layout."""
    root = Path(target).absolute()
    cfg = deepcopy(config)
    ref = case["checkpoints"]["target"]
    trace.review.require_framework(image, case)
    trace.review.require_service_data(case)
    require(
        image["versions"]["vllm_ascend"] == "0.30.0"
        and bound_sha(hardware_sha256)
        and hardware_sha256 != digest(["unbound", case["hardware"]])
        and bound_sha(patch_sha256)
        and type(timeout_s) is int
        and 1 <= timeout_s <= 600
        and root.resolve() == root
        and case["model"]["dtype"] == "BF16"
        and ref["name"] == case["model"]["name"]
        and case["model"].get("revision", ref["revision"]) == ref["revision"]
        and "chunked_prefill" not in cfg
        and type(chunked_prefill) is bool
        and cfg["dp"] == cfg["pp"] == 1
        and all(cfg[k] == 0 for k in ("graph", "mtp", "prefix_cache"))
        and type(resources) is list
        and all(type(i) is int and i >= 0 for i in resources)
        and host._mapping(physical, visible, dict(resources=resources)) == cfg["tp"] > 1
        and cfg["tp"] <= case["hardware"]["devices"]
        and (prompt_ids is None or "state_probe" in case),
        "need the reviewed BF16 eager TP patch, probe and physical layout",
    )
    trace.review._image(image, archive_sha256)
    args = host.launch.engine_args(root, cfg, chunked_prefill, cfg["tp"])
    require(not host.launch.sync_issues(args), "unsupported synchronous patch probe")
    checkpoint = trace.state.checkpoint
    info = checkpoint.inventory(root)
    require(
        checkpoint.pin(info, ref["name"], ref["revision"]) == ref
        and info["config_sha256"] == case["model"]["config_sha256"]
        and cfg["max_model_len"] <= info["max_position_embeddings"],
        "different patch checkpoint or position limit",
    )
    probe_case = deepcopy(
        {k: case[k] for k in ("model", "checkpoints", "hardware", "state_probe") if k in case}
    )
    probe_case.update(baseline=cfg, chunked_prefill=chunked_prefill)
    frozen = case.get("state_probe", {})
    ids, spec = trace.state._freeze(
        root, probe_case, prompt_ids, frozen.get("decode_steps", 3), frozen.get("repeats", 3)
    )
    require(
        cfg["max_num_batched_tokens"] >= len(ids)
        and (not chunked_prefill or cfg["prefill_chunk"] >= len(ids)),
        "split patch-state prefill",
    )
    metadata = trace.templates.inspect_model(root)
    ticket = dict(
        schema="switch-patch-state/v1",
        case=probe_case,
        prompt_ids=ids,
        integration_request=dict(state_probe=spec),
        patch_sha256=patch_sha256,
    )
    return dict(
        schema="switch-patch-contract/v1",
        ticket=ticket,
        hardware_sha256=hardware_sha256,
        visibility_sha256=digest([physical, visible, resources]),
        settings=dict(cfg, chunked_prefill=chunked_prefill),
        timeout_s=timeout_s,
        layout_sha256=digest(trace.merge.make_layout(probe_case)),
        pins=trace.rpc.pins(),
        model_path_sha256=digest(str(root)),
        template_sha256=metadata["template_sha256"],
        stop_ids=metadata["stop_ids"],
        worker_pins=deepcopy(image["worker_pins"]),
        image_sha256=digest(image),
        archive_sha256=archive_sha256,
        patch_sha256=patch_sha256,
        weights_sha256=ref["weights_sha256"],
        runtime_sha256=host.candidate_identity(
            image, archive_sha256, cfg, chunked_prefill, patch_sha256
        ),
        control_sha256=host.candidate_identity(image, archive_sha256, cfg, chunked_prefill),
        scripts={
            name: script_id("switch_" + name + ".py")
            for name in (
                "ascend_patch_state",
                "patch_evidence",
                "patch_parity",
                "patch_activation",
                "ascend_trace_host",
                "ascend_trace_driver",
                "ascend_state",
                "state_trace",
                "ascend_trace_rpc",
                "ascend_review",
            )
        },
    )


def operation(contract, grant_sha256, head, index, nonce):
    arm = ARMS[index % 3]
    patch = contract["patch_sha256"] if arm == "enabled" else None
    permit = dict(
        action="patch_state",
        arm=arm,
        index=index // 3,
        nonce=nonce,
        patch_sha256=patch,
        binding_sha256=patch,
        tp=contract["settings"]["tp"],
        ticket_sha256=digest(contract["ticket"]),
        layout_sha256=contract["layout_sha256"],
        pins=contract["pins"],
        weights_sha256=contract["weights_sha256"],
        runtime_sha256=contract["runtime_sha256" if patch else "control_sha256"],
    )
    return dict(
        action="patch_state",
        grant_sha256=grant_sha256,
        head_sha256=head,
        contract_sha256=digest(contract),
        permit=permit,
    )


def _observe(raw, contract, engine, patch):
    permit = raw["operation"]["permit"]
    sample = digest(permit)
    pins = contract["worker_pins"]
    raw["before"] = trace._ranks(engine, sample, contract, pins)
    pin = permit["patch_sha256"]
    with host.probe.quality_patch(
        engine,
        name="new_optimized" if pin else "new_native",
        sample_sha256=sample,
        worker_pins=pins,
        patch=patch if pin else None,
        patch_sha256=pin,
        timeout_s=contract["timeout_s"],
    ) as active:
        raw["active"] = active
        session = dict(
            engine=engine,
            worker_pins=pins,
            request_id=raw["request_id"],
            timeout_s=contract["timeout_s"],
            fresh=True,
            released=False,
            activation_sha256=digest([sample, active]),
            **{k: permit[k] for k in ("arm", "binding_sha256", "runtime_sha256", "weights_sha256")},
        )
        raw["observation"] = driver.observe_patch(session, permit, contract["ticket"])
    raw["after"] = trace._ranks(engine, sample, contract, pins)
    require(activation.verify(contract, raw) == host.probe.clock_domain(), "worker clock changed")


def _attempt(meter, audit, contract, op, launch, patch):
    n = meter.index
    try:
        lease = meter.begin("patch_state_" + op["permit"]["arm"], op)
        require(meter.head == op["head_sha256"] and meter.index == n, "concurrent patch attempt")
        raw = dict(
            operation=op, lease_sha256=lease, request_id=secrets.token_hex(32), released=False
        )
        engine = launch()
        try:
            _observe(raw, contract, engine, patch)
            meter.guard()
        except BaseException as exc:
            raw["failure"] = type(exc).__name__
            raise
        finally:
            require(engine.close() is True, "patch engine not released")
            raw["released"] = True
            proof = _publish(audit, n, raw)
            _flush(audit)
            meter.finish(proof)
        require(
            time.time_ns() < meter.grant["expires_unix_ns"]
            and meter.assert_released()["settlements"] == n + 1,
            "patch deadline or budget exceeded",
        )
        return raw
    except BaseException:
        meter.abort()
        raise


def _collect(meter, contract, approve, launch, patch):
    from switch_patch_evidence import fresh_processes, validate

    meter.guard()
    grant = meter.grant
    require(
        meter.assert_released()["settlements"] == 0
        and digest(contract) == grant["review_sha256"]
        and contract["hardware_sha256"] == grant["hardware_sha256"]
        and len(grant["resources"]) == contract["settings"]["tp"],
        "unreviewed or reused patch grant",
    )
    audit = meter.root / ("patch-state-" + grant["allocation_sha256"])
    audit.mkdir(mode=0o700, exist_ok=False)
    _private(audit)
    raws = []
    used = set()
    total = 3 * contract["ticket"]["case"]["state_probe"]["repeats"]
    for i in range(total):
        meter.guard()
        op = operation(contract, meter.pin, meter.head, i, secrets.token_hex(32))
        require(
            approve(deepcopy(op)) == digest(op) and digest(contract) == grant["review_sha256"],
            "patch attempt denied or changed",
        )
        raws.append(_attempt(meter, audit, contract, op, launch, patch))
        fresh_processes(raws[-1], used)
        result = parity.compare(
            contract["ticket"],
            [r["observation"] for r in raws],
            worker_sha256=contract["pins"]["observer"],
        )
        if result["first_difference"] is not None:
            _publish(audit, len(raws), dict(result=result, settlement=meter.assert_released()))
            _flush(audit)
            raise ValueError(f"patch state divergence {result['first_difference']}")
    proof = dict(
        contract=contract,
        grant=grant,
        settlement=meter.assert_released(),
        closed=meter.state["closed"],
        raws=raws,
    )
    pin = digest(proof)
    validate(proof, pin, scope=grant["scope"])
    require(_publish(audit, total, proof) == pin, "changed patch archive")
    _flush(audit)
    return proof, pin


def run(
    target,
    *,
    case,
    config,
    chunked_prefill,
    patch,
    patch_sha256,
    shared,
    grant,
    grant_sha256,
    approve,
    archive,
    archive_sha256,
    release,
    timeout_s=300,
    prompt_ids=None,
):
    """Execute only under an independently authorized, externally time-bounded TP allocation."""
    require(
        sys.platform == "linux"
        and grant["scope"] == "ascend"
        and callable(approve)
        and callable(patch)
        and release == "0.30.0",
        "authorized Linux patch supervisor required",
    )
    root = Path(target).absolute()
    config = deepcopy(config)
    folder = Path(shared).absolute()
    require(
        folder.resolve() == folder
        and root not in (folder, *folder.parents)
        and trace.state.dispatch.pair.dataset.ROOT not in (folder, *folder.parents),
        "need separate private patch storage",
    )
    meter = Meter(shared, grant=grant, grant_sha256=grant_sha256)
    meter.guard()
    physical, visible = os.getenv("ASCEND_VISIBLE_DEVICES"), os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    image = host.launch.audit_image("/", release)
    require(
        trace.rpc.audit_sources() == trace.rpc.pins()["sources"], "different TP source inventory"
    )
    host.delivery.verify(archive, expected_sha256=archive_sha256, scripts=Path(__file__).parent)
    snap = host._snapshot(root)
    contract = prepare(
        root,
        case=case,
        config=config,
        chunked_prefill=chunked_prefill,
        patch_sha256=patch_sha256,
        image=image,
        archive_sha256=archive_sha256,
        hardware_sha256=grant["hardware_sha256"],
        physical=physical,
        visible=visible,
        resources=grant["resources"],
        timeout_s=timeout_s,
        prompt_ids=prompt_ids,
    )

    def launch():
        require(host._snapshot(root) == snap, "patch checkpoint changed")
        return host._launch(
            meter,
            root=root,
            options=host.launch.engine_args(root, config, chunked_prefill, config["tp"]),
            image=image,
            physical=physical,
            visible=visible,
            stops=contract["stop_ids"],
            timeout=timeout_s,
        )

    result = _collect(meter, contract, approve, launch, patch)
    require(host._snapshot(root) == snap, "patch checkpoint changed before release")
    return result
