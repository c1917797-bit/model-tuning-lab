"""Metered service-state review. Only run() may start an authorized, private engine."""

from contextlib import contextmanager
from copy import deepcopy
import os
from pathlib import Path
import secrets
import sys
import time

import switch_adaptation as adaptation
import switch_ascend_host as host
import switch_ascend_review as review
import switch_ascend_state as state
import switch_ascend_templates as templates
import switch_ascend_trace as trace
import switch_ascend_trace_binding as binding
import switch_ascend_trace_merge as merge
import switch_ascend_trace_rpc as rpc
from switch_ascend_lease import Meter, _flush, _private, _publish
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha

SCHEMA = "switch-ascend-state-host/v1"


def _bindings(folder, ticket):
    work = ticket["integration_request"]
    record = adaptation._load(folder, "bindings.json")
    adaptation.preflight(folder, work, ticket["case"], record)
    require(record.keys() == {"active", "checks"}, "ambiguous adapter binding")
    for item in record["checks"].values():
        for spec in item.get("interfaces", {}).values():
            parts = spec["symbol"].split(".")
            require(
                len(parts) == 2 and parts[-1] == "forward" and spec["positional"] >= 1,
                "need supported upstream module forwards",
            )
    return record


def _binding_pin(record):
    return digest([record["active"], record["checks"]])


def prepare(
    source,
    target,
    folder,
    ticket,
    *,
    ticket_sha256,
    image,
    archive_sha256,
    hardware_sha256,
    physical,
    visible,
    resources,
    timeout_s=300,
):
    """Rebuild the reviewed request from both checkpoints without touching an accelerator."""
    case = ticket["case"]
    cfg = case["baseline"]
    work = ticket["integration_request"]
    spec = ticket["state_probe"]
    require(
        digest(ticket) == ticket_sha256
        and ticket["action"] == "review_integration"
        and ticket["phase"] in ("quote", "screen")
        and image["versions"]["vllm_ascend"] == "0.30.0"
        and case["model"]["dtype"] == "BF16"
        and type(timeout_s) is int
        and 1 <= timeout_s <= 600
        and bound_sha(hardware_sha256)
        and hardware_sha256 != digest(["unbound", case["hardware"]])
        and type(resources) is list
        and all(type(i) is int and i >= 0 for i in resources)
        and host._mapping(physical, visible, dict(resources=resources)) == cfg["tp"] > 1
        and cfg["tp"] <= case["hardware"]["devices"]
        and cfg["pp"] == cfg["dp"] == 1
        and all(cfg[k] == 0 for k in ("graph", "prefix_cache", "mtp"))
        and "chunked_prefill" not in cfg
        and cfg["max_num_batched_tokens"] >= spec["prompt_tokens"]
        and (
            not case.get("chunked_prefill", True) or cfg["prefill_chunk"] >= spec["prompt_tokens"]
        ),
        "need the reviewed eager, uncached TP state ticket and exclusive physical IDs",
    )
    runtime = review._image(image, archive_sha256)
    roots = state._roots(source, target)
    path = Path(folder).absolute()
    _private(path)
    require(
        path.resolve() == path
        and all(root not in (path, *path.parents) for root in roots.values()),
        "independent private service-state folder required",
    )
    staged = ticket["phase"] == "screen"
    require(
        state._PINS.intersection(case)
        == ({state.budget.PIN, state.budget.funding.PIN} if staged else set()),
        "wrong state probe phase",
    )
    rebuilt = state._ticket(
        roots,
        case,
        ticket["catalog"],
        ticket["prompt_ids"],
        ticket["phase"],
        spec["decode_steps"],
        spec["repeats"],
        runtime if staged else None,
    )
    require(digest(rebuilt) == ticket_sha256, "changed model pair or state runtime")
    records = _bindings(path, ticket)
    root = roots["target"]
    metadata = templates.inspect_model(root)
    chunked = case.get("chunked_prefill", True)
    host.launch.engine_args(root, cfg, chunked, len(resources))
    return dict(
        schema=SCHEMA,
        ticket_sha256=ticket_sha256,
        phase=ticket["phase"],
        request_sha256=digest(work),
        binding_sha256=_binding_pin(records),
        layout_sha256=digest(merge.make_layout(case)),
        pins=rpc.pins(),
        runtime_sha256=runtime,
        hardware_sha256=hardware_sha256,
        weights_sha256=spec["weights_sha256"],
        template_sha256=metadata["template_sha256"],
        stop_ids=metadata["stop_ids"],
        image_sha256=digest(image),
        archive_sha256=archive_sha256,
        visibility_sha256=digest([physical, visible, resources]),
        settings=dict(cfg, chunked_prefill=chunked),
        steps=spec["decode_steps"] + 1,
        repeats=spec["repeats"],
        timeout_s=timeout_s,
        scripts={
            name: script_id("switch_" + name + ".py")
            for name in (
                "ascend_trace_host",
                "ascend_trace",
                "ascend_trace_binding",
                "ascend_trace_worker",
                "ascend_trace_reader",
                "ascend_trace_merge",
                "ascend_trace_rpc",
                "ascend_trace_driver",
                "ascend_trace_interfaces",
                "upstream",
                "ascend_probe_worker",
                "ascend_state",
                "state_trace",
                "adaptation",
                "ascend_delivery",
                "ascend_review",
            )
        },
    )


def _ranks(engine, sample, contract, pins):
    observed = engine.verify()
    require(
        observed["template_sha256"] == contract["template_sha256"]
        and observed["eos"] in contract["stop_ids"],
        "different template or stop token",
    )
    rows = host.probe.inspect_workers(
        engine, sample_sha256=sample, worker_pins=pins, timeout_s=contract["timeout_s"]
    )
    host._ranks(rows, contract["settings"], contract["settings"]["tp"])
    require(
        len({row["pid"] for row in rows}) == len(rows)
        and all(row["patch_sha256"] is None for row in rows),
        "repeated process or unexpected compute patch",
    )
    return dict(process=deepcopy(observed), ranks=rows)


@contextmanager
def _observe_binding(engine, sample, contract, records, before, raw):
    ranks = before["ranks"]
    adapted = records is not None

    def rpc(action):
        return host.probe.rpc(
            engine,
            binding.dispatch,
            action,
            sample,
            records,
            contract["settings"],
            contract["steps"],
            timeout_s=contract["timeout_s"],
        )

    def audit(action):
        rows = host.probe._ordered(rpc(action), len(ranks))
        for row, rank in zip(rows, ranks):
            require(
                all(
                    row[k] == rank[k]
                    for k in ("rank", "pid", "replica", "stage", "lane", "device", "world")
                )
                and row["worker_sha256"] == contract["scripts"]["ascend_trace_binding"]
                and row["sample_sha256"] == sample
                and row["active"] is (action == "install")
                and row["binding_sha256"]
                == (contract["binding_sha256"] if action != "inspect" else None),
                "different binding activation or worker",
            )
            if action != "inspect":
                expected = 0 if action == "install" else contract["steps"]
                require(
                    "root" in row["hits"] and all(n == expected for n in row["hits"].values()),
                    "incomplete binding hits",
                )
        return rows

    raw["disabled"] = audit("inspect")
    if adapted:
        try:
            raw["active"] = audit("install")
            yield
            raw["rollback"] = audit("release")
            require(
                all(
                    a["hits"].keys() == b["hits"].keys()
                    for a, b in zip(raw["active"], raw["rollback"])
                ),
                "changed binding coverage",
            )
        except BaseException:
            rpc("abort")
            raise
    else:
        yield
    require(raw["disabled"] == audit("inspect"), "binding remained after observation")


class _Supervisor:
    def __init__(self, meter, contract, records, pins, audit, approve, launch):
        self.meter, self.contract, self.records = meter, contract, records
        self.pins, self.audit, self.approve, self.launch = pins, audit, approve, launch
        self.review = digest(contract)
        self.pending = None
        self.count = 0
        self.seen = set()

    def authorize(self, permit):
        c, meter = self.contract, self.meter
        meter.guard()
        n = c["repeats"]
        arm = "native" if self.count < n else "adapted"
        require(
            self.pending is None
            and self.count < 2 * n
            and meter.assert_released()["settlements"] == self.count
            and meter.grant["review_sha256"] == digest(c) == self.review
            and meter.grant["hardware_sha256"] == c["hardware_sha256"]
            and permit["action"] == "service_state_probe"
            and permit["arm"] == arm
            and type(permit["index"]) is int
            and permit["index"] == self.count % n
            and permit["tp"] == c["settings"]["tp"]
            and permit["layout_sha256"] == c["layout_sha256"]
            and permit["pins"] == c["pins"]
            and permit["worker_sha256"] == c["pins"]["observer"]
            and bound_sha(permit["nonce"])
            and permit["nonce"] not in self.seen
            and all(
                permit[k] == c[k] for k in ("ticket_sha256", "runtime_sha256", "weights_sha256")
            )
            and permit["binding_sha256"] == (None if arm == "native" else c["binding_sha256"]),
            "unauthorized state attempt, stale permit or wrong arm",
        )
        op = dict(
            action="service_state_probe",
            grant_sha256=meter.pin,
            contract=deepcopy(c),
            permit=deepcopy(permit),
            head_sha256=meter.head,
        )
        require(self.approve(deepcopy(op)) == digest(op), "state probe denied")
        self.pending = op
        self.seen.add(permit["nonce"])
        return digest(permit)

    @contextmanager
    def activate(self, arm, permit):
        op, self.pending = self.pending, None
        c, meter = self.contract, self.meter
        require(
            op is not None
            and op["permit"] == permit
            and arm == permit["arm"]
            and digest(c) == self.review
            and _binding_pin(self.records) == c["binding_sha256"],
            "missing or changed single-use approval",
        )
        try:
            sample = meter.begin("state_" + arm, op)
            require(meter.head == op["head_sha256"], "concurrent state allocation")
            raw = dict(sample_sha256=sample, operation=op, released=False)
            engine = self.launch()
            try:
                raw["before"] = _ranks(engine, sample, c, self.pins)
                with _observe_binding(
                    engine,
                    sample,
                    c,
                    self.records if arm == "adapted" else None,
                    raw["before"],
                    raw,
                ):
                    raw["request_id"] = secrets.token_hex(32)
                    raw["activation_sha256"] = digest(raw)
                    session = dict(
                        engine=engine,
                        request_id=raw["request_id"],
                        worker_pins=deepcopy(self.pins),
                        timeout_s=c["timeout_s"],
                        activation_sha256=raw["activation_sha256"],
                        fresh=True,
                        released=False,
                        arm=arm,
                        binding_sha256=permit["binding_sha256"],
                        runtime_sha256=c["runtime_sha256"],
                        weights_sha256=c["weights_sha256"],
                        image_sha256=c["image_sha256"],
                    )
                    yield session
                raw["after"] = _ranks(engine, sample, c, self.pins)
                require(
                    raw["before"]["process"] == raw["after"]["process"]
                    and [r["state_sha256"] for r in raw["before"]["ranks"]]
                    == [r["state_sha256"] for r in raw["after"]["ranks"]],
                    "state probe worker changed",
                )
                meter.guard()
            except BaseException as exc:
                raw["failure"] = type(exc).__name__
                raise
            finally:
                require(engine.close() is True, "state engine not released")
                raw["released"] = True
                pin = _publish(self.audit, self.count, raw)
                _flush(self.audit)
                lease = meter.finish(pin)
            require(
                time.time_ns() < meter.grant["expires_unix_ns"]
                and meter.assert_released()["settlements"] == self.count + 1,
                "state deadline or charge exceeded",
            )
            self.count += 1
            session.update(released=True, release_sha256=lease["release_sha256"])
        except BaseException:
            meter.abort()
            raise


def run(
    source,
    target,
    folder,
    ticket,
    *,
    ticket_sha256,
    shared,
    grant,
    grant_sha256,
    approve,
    archive,
    archive_sha256,
    release,
    author,
    timeout_s=300,
):
    """Use a fresh externally issued grant and explicit approval for each repeat and arm."""
    require(
        sys.platform == "linux" and grant["scope"] == "ascend" and callable(approve),
        "authorized Linux state supervisor required",
    )
    ticket = deepcopy(ticket)
    meter = Meter(shared, grant=grant, grant_sha256=grant_sha256)
    meter.guard()
    require(meter.assert_released()["settlements"] == 0, "fresh state allocation required")
    physical, visible = os.getenv("ASCEND_VISIBLE_DEVICES"), os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    image = host.launch.audit_image("/", release)
    require(release == "0.30.0", "unsupported TP state image")
    require(rpc.audit_sources() == rpc.pins()["sources"], "different TP source inventory")
    host.delivery.verify(archive, expected_sha256=archive_sha256, scripts=Path(__file__).parent)
    root = Path(target).absolute()
    folder = Path(folder).absolute()
    snap = host._snapshot(root)
    contract = prepare(
        source,
        target,
        folder,
        ticket,
        ticket_sha256=ticket_sha256,
        image=image,
        archive_sha256=archive_sha256,
        hardware_sha256=meter.grant["hardware_sha256"],
        physical=physical,
        visible=visible,
        resources=meter.grant["resources"],
        timeout_s=timeout_s,
    )
    require(meter.grant["review_sha256"] == digest(contract), "unreviewed state execution")
    audit = folder / "state-leases"
    audit.mkdir(mode=0o700, exist_ok=False)
    _private(audit)
    records = _bindings(folder, ticket)
    cfg = ticket["case"]["baseline"]

    def launch():
        require(
            host._snapshot(root) == snap and _bindings(folder, ticket) == records,
            "state model or binding changed",
        )
        return host._launch(
            meter,
            root=root,
            options=host.launch.engine_args(
                root, cfg, contract["settings"]["chunked_prefill"], cfg["tp"]
            ),
            image=image,
            physical=physical,
            visible=visible,
            stops=contract["stop_ids"],
            timeout=timeout_s,
        )

    owner = _Supervisor(meter, contract, records, image["worker_pins"], audit, approve, launch)
    report = trace.collect(
        folder,
        ticket,
        ticket_sha256=ticket_sha256,
        runtime_sha256=contract["runtime_sha256"],
        author=author,
        authorize=owner.authorize,
        activate=owner.activate,
    )
    bill = meter.assert_released()
    require(
        bill["settlements"] == owner.count == 2 * contract["repeats"]
        and bill["scope"] == "ascend"
        and owner.pending is None,
        "incomplete paired state charges",
    )
    proof = dict(contract=contract, report=report, settlement=bill)
    pin = _publish(audit, owner.count, proof)
    _flush(audit)
    return dict(proof, sha256=pin, deployment_permitted=False)
