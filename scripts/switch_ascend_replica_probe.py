"""Join independent, synchronous TP/PP probes without inventing rank observations."""

from copy import deepcopy

import switch_ascend_engine as launch
import switch_ascend_probe as probe
from switch_rewrite_preflight import settings
from switch_trial import digest, require
from switch_tuning import bound_sha

SCHEMA = "switch-ascend-replica-binding/v1"
COORDS = ("rank", "replica", "stage", "lane")


def _local_arm(arm, part, pid, record):
    # Bind the original ordered masks and the frontend PID into each local
    # probe contract. A new process cannot replay a previous partition.
    pin = digest([part, pid, record["physical"], record["visible"]])
    return dict(arm, devices=len(part["resources"]), partition_sha256=pin)


def _project(record, arm, cfg, chunk, sample, resources):
    """Derive global coordinates only after checking each original process and partition."""
    count = arm["devices"]
    dp, stride = cfg["dp"], cfg["tp"] * cfg["pp"]
    local = dict(cfg, dp=1)
    require(
        record["schema"] == SCHEMA
        and len(resources) == count == dp * stride
        and dp > 1
        and record["sample_sha256"] == sample
        and len(record["probes"]) == dp
        and bound_sha(record["clock_sha256"])
        and record["worker_pins"].keys() == {"worker", "runner"}
        and all(map(bound_sha, record["worker_pins"].values())),
        "unbound replica group",
    )
    visible = launch.mapped_devices(record["physical"], record["visible"], resources)
    seen_pids, seen_pins, rows = set(), set(), []
    for r, member in enumerate(record["probes"]):
        offset = r * stride
        block = slice(offset, offset + stride)
        part = dict(
            replica=r,
            replicas=dp,
            visible=",".join(map(str, visible[block])),
            resources=resources[block],
        )
        header = member["contract"]
        local_arm = _local_arm(arm, part, member["pid"], record)
        require(
            type(member["pid"]) is int
            and member["pid"] > 0
            and member["pid"] not in seen_pids
            and digest(member["partition"]) == digest(part)
            and header["devices"] == stride
            and header["clock_sha256"] == record["clock_sha256"]
            and header["probe_sha256"] == probe.code_pin()
            and header["sample_sha256"] == sample
            and header["worker_pins"] == record["worker_pins"]
            and header["arm_sha256"] == digest(local_arm)
            and header["settings_sha256"] == settings(local, chunk)
            and digest(header["settings"]) == digest(dict(local, chunked_prefill=chunk))
            and len(member["metadata"]) == stride,
            "different replica partition, clock or settings",
        )
        seen_pids.add(member["pid"])
        coords, devices = set(), set()
        for i, meta in enumerate(member["metadata"]):
            w, state, base = meta["where"], meta["state"], meta["base"]
            pin = state["activation_sha256"]
            require(
                all(type(w[k]) is int for k in (*COORDS, "device", "world"))
                and w["rank"] == i
                and w["world"] == stride
                and w["replica"] == 0
                and 0 <= w["lane"] < cfg["tp"]
                and 0 <= w["stage"] < cfg["pp"]
                and 0 <= w["device"] < stride
                and w["device"] not in devices
                and (w["stage"], w["lane"]) not in coords
                and type(base["pid"]) is int
                and base["pid"] > 0
                and base["pid"] not in seen_pids
                and base["contract"] == digest(header)
                and digest(base["where"]) == digest(w)
                and base["clock"] == record["clock_sha256"]
                and base["source"] == record["worker_pins"]
                and digest(base["settings"])
                == digest(
                    {
                        k: header["settings"][k]
                        for k in (
                            "tp",
                            "pp",
                            "dp",
                            "max_num_seqs",
                            "max_num_batched_tokens",
                            "max_model_len",
                            "prefix_cache",
                            "mtp",
                            "chunked_prefill",
                        )
                    }
                )
                and state["state_sha256"] == digest([base, None])
                and state["patch_sha256"] is None
                and state["quiescent"] is True
                and bound_sha(pin)
                and pin not in seen_pins
                and all(
                    state[k] == header[k]
                    for k in ("arm_sha256", "settings_sha256", "sample_sha256")
                )
                and all(type(state[k]) is int and state[k] == w[k] for k in COORDS),
                "aliased, stale or inconsistent replica worker",
            )
            coords.add((w["stage"], w["lane"]))
            devices.add(w["device"])
            seen_pids.add(base["pid"])
            seen_pins.add(pin)
            where = dict(w, rank=offset + i, replica=r, device=offset + w["device"], world=count)
            global_state = dict(
                state,
                rank=offset + i,
                replica=r,
                arm_sha256=digest(arm),
                settings_sha256=settings(cfg, chunk),
            )
            rows.append(dict(where=where, state=global_state, base=base))
    return rows


def verify_binding(record, start, resources):
    """Rebuild the public rank view from the private local activation records."""
    rows = _project(
        record,
        start["arm"],
        start["config"],
        start["chunked_prefill"],
        start["sample_sha256"],
        resources,
    )
    expected = []
    for row in rows:
        state = row["state"].copy()
        state.pop("patch_sha256")
        state["before_sha256"] = state.pop("state_sha256")
        expected.append(state)
    require(digest(expected) == digest(start["ranks"]), "different global replica activation")


def verify_fixed(binding, start, manifest, name, *, expected_request=None):
    """Match one private activation to its role and actual scheduler allocation."""
    from switch_ascend_lease import _check
    from switch_rewrite_budget import STEPS

    require(
        type(binding) is dict and binding.keys() == {"record", "grant", "owner", "request"},
        "missing fixed replica evidence",
    )
    grant, owner, request = (binding[k] for k in ("grant", "owner", "request"))
    _check(grant, owner["grant_sha256"])
    require(
        grant["scope"] == "ascend"
        and grant["hardware_sha256"] == start["arm"]["hardware_sha256"]
        and all(
            grant[k] == manifest[k] for k in ("hardware_sha256", "allocation_sha256", "limit_ns")
        )
        and owner.keys()
        == {"pid", "grant_sha256", "purpose", "request_sha256", "nonce", "start_ns"}
        and owner["purpose"] == "benchmark"
        and owner["request_sha256"] == digest(request)
        and request.keys()
        == {
            "review_sha256",
            "old_best_sha256",
            "plan_sha256",
            "decision_sha256",
            "task_sha256",
            "section",
            "budget_sha256",
            "receipts_sha256",
        }
        and request["review_sha256"] == grant["review_sha256"]
        and request["plan_sha256"] == manifest["plan_sha256"]
        and request["decision_sha256"] == manifest["decision_sha256"]
        and request["task_sha256"] == digest(manifest)
        and name in ("new_optimized", "old_best")
        and request["section"]
        in [list(step) for step in (STEPS if name == "new_optimized" else STEPS[2:])]
        and all(bound_sha(request[k]) for k in ("budget_sha256", "old_best_sha256"))
        and type(request["receipts_sha256"]) is list
        and request["receipts_sha256"]
        and all(map(bound_sha, request["receipts_sha256"]))
        and (expected_request is None or digest(request) == digest(expected_request)),
        "different replica approval, allocation or benchmark lease",
    )
    verify_binding(binding["record"], start, grant["resources"])


def capture_fixed(handle, start, manifest, name):
    """Snapshot the live metered session before allowing any replica prompts."""
    session = getattr(handle, "owner", None)
    sample = start["sample_sha256"]
    require(
        start["config"]["dp"] > 1
        and getattr(session, "kind", None) == "benchmark"
        and session.name == name
        and session.sid == sample
        and session.base.meter is session.meter
        and sample in getattr(session, "replica_evidence", {}),
        "missing metered replica activation",
    )
    meter = session.meter
    meter.guard()
    binding = deepcopy(
        dict(
            record=session.replica_evidence[sample],
            grant=meter.grant,
            owner=meter.active,
            request=meter.request,
        )
    )
    require(binding["owner"]["grant_sha256"] == meter.pin, "different live replica grant")
    verify_fixed(binding, start, manifest, name)
    return binding


def verify_control(plan, doc):
    profiles = plan["preflight"]["profiles"]
    require(profiles["new"].get("coordinated_dp") is True, "unrequested replica evidence")
    proofs = doc["replicas"]
    seen = set()
    for events in doc["activations"]:
        for event in events:
            start = event["start"]
            if start["config"]["dp"] == 1:
                continue
            sample = start["sample_sha256"]
            require(sample in proofs and sample not in seen, "missing or reused replica proof")
            verify_binding(proofs[sample], start, doc["grant"]["resources"])
            seen.add(sample)
    require(seen and seen == proofs.keys(), "incomplete replica control")


class _Worker:
    def __init__(self, group, worker, local, global_row):
        self.group = group
        self.worker, self.local, self.global_row = worker, local, global_row

    def state(self):
        actual = self.worker.state()
        fixed = {
            k: v
            for k, v in actual.items()
            if k not in ("patch_sha256", "state_sha256", "quiescent")
        }
        require(
            self.local.keys() == actual.keys()
            and digest(fixed) == digest({k: self.local[k] for k in fixed}),
            "replica worker identity changed",
        )
        return dict(
            actual,
            **{k: self.global_row[k] for k in ("rank", "replica", "settings_sha256", "arm_sha256")},
        )

    def read_execution(self, index):
        return self.group.consume(self.global_row["rank"], index)

    def enable_patch(self, pin):
        self.worker.enable_patch(pin)

    def disable_patch(self):
        self.worker.disable_patch()

    def release(self):
        result = self.worker.release()
        require(
            type(result["rank"]) is int
            and result["rank"] == self.local["rank"]
            and result["activation_sha256"] == self.local["activation_sha256"],
            "foreign replica release",
        )
        return dict(result, rank=self.global_row["rank"])


class _Group(probe._Owner):
    def __init__(self, base, sample, timeout, count):
        super().__init__(base, sample, timeout, count)
        self.members = []

    def workers(self):
        return [
            _Worker(self, worker, meta["state"], row["state"])
            for (worker, meta), row in zip(
                ((w, m) for o in self.members for w, m in zip(o.workers(), o.metadata)),
                self.metadata,
            )
        ]

    def call(self, op, *args):
        require(not self.closed and op == "read", "unexpected replica probe operation")
        batch, base = self.engine, self.base
        routes = {rid: slot % len(self.members) for rid, (slot, _, _) in batch.admitted.items()}
        require(
            routes == base.routes and batch.internal == base.internal, "different replica routing"
        )
        rows = []
        for r, owner in enumerate(self.members):
            expected = {key for key, rid in batch.internal.items() if routes[rid] == r}
            replies = owner.all("read", *args)
            for raw, meta in zip(replies, owner.metadata):
                require(
                    all(type(raw[k]) is int and raw[k] == meta["where"][k] for k in COORDS)
                    and {k for step in raw["rows"] for k in step["new"]} == expected
                    and all(
                        step["counts"] and step["counts"].keys() <= expected for step in raw["rows"]
                    ),
                    "worker data outside assigned replica",
                )
                rows.append(dict(raw, rank=len(rows), replica=r))
        return rows

    def consume(self, rank, index):
        packet = super().consume(rank, index)
        if not self.queue:
            self.base.finish_group()
        return packet

    def trace(self, raw):
        depth = self.base.job["options"]["pipeline_parallel_size"]
        if depth == 1:
            return super().trace(raw)
        joined = launch.pipeline.join(self.engine, self.base.pipeline, raw, self.base.routes, depth)
        return probe._trace(raw, joined)

    def close(self):
        if self.closed:
            return
        self.closed = True
        errors = []
        for owner in self.members:
            try:
                owner.close()
            except BaseException as exc:
                errors.append(exc)
        if errors:
            raise errors[0]


def attach(
    base, *, sample_sha256, arm, config, chunked_prefill, worker_pins, timeout_s, patch=None
):
    """Install the existing reversible probe once per real local worker."""
    group = _Group(base, sample_sha256, timeout_s, arm["devices"])
    try:
        base.verify()
        unmodified = dict(config, dp=1)
        require(len(base.engines) == config["dp"] > 1, "wrong replica count")
        record = dict(
            schema=SCHEMA,
            sample_sha256=sample_sha256,
            worker_pins=deepcopy(worker_pins),
            clock_sha256=probe.clock_domain(),
            physical=base.job["physical"],
            visible=base.job["visible"],
            probes=[],
        )
        for engine in base.engines:
            part = engine.ready["partition"]
            owner = probe.attach(
                engine,
                sample_sha256=sample_sha256,
                arm=_local_arm(arm, part, engine.ready["pid"], record),
                config=unmodified,
                chunked_prefill=chunked_prefill,
                worker_pins=worker_pins,
                timeout_s=timeout_s,
                patch=patch,
            )
            group.members.append(owner)
            record["probes"].append(
                dict(
                    pid=engine.ready["pid"],
                    partition=deepcopy(part),
                    contract=deepcopy(owner.contract),
                    metadata=deepcopy(owner.metadata),
                )
            )
        group.metadata = _project(
            record, arm, config, chunked_prefill, sample_sha256, base.meter.grant["resources"]
        )
        group.evidence = record
    except BaseException:
        group.close()
        raise
    return group
