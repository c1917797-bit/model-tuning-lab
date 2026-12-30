"""Recover a private four-section engine validation. No leases or timing are synthesized."""

from copy import deepcopy
import json
from pathlib import Path

import switch_large_dispatch as dispatch
import switch_large_evidence as evidence
import switch_concurrent_gate as gate
import switch_rewrite_budget as budget
import switch_rewrite_concurrent as concurrent
from switch_auto_workload import _publish
from switch_trial import digest, require, script_id


def _json(obj):
    return json.loads(
        json.dumps(
            obj, default=lambda p: str(p) if isinstance(p, Path) else _invalid(), allow_nan=False
        )
    )


def _invalid():
    raise TypeError("expected local paths or JSON data")


def _commitment(plan, record):
    pending = concurrent.commitment(plan)
    if pending:
        require(
            digest({key: record.get(key) for key in pending}) == digest(pending),
            "changed concurrent reservation",
        )
    return pending


class _Log:
    """Atomic no-clobber records. An external head pin detects lost suffixes."""

    def __init__(self, path, header, expected, write):
        root = self.root = evidence._local(path)
        if write and expected is None:
            root.mkdir(parents=True, exist_ok=True)
        require(root.is_dir() and not root.is_symlink(), "private cycle directory required")
        self.data, self.pin, self.index = [], None, 0
        for i, p in enumerate(
            sorted(p for p in root.iterdir() if not p.name.startswith(".pending-"))
        ):
            require(
                p.name == f"{i:08d}.json" and p.is_file() and not p.is_symlink(),
                "unexpected cycle entry or missing prefix",
            )
            row = json.loads(p.read_bytes(), object_pairs_hook=evidence.switch_checkpoint._unique)
            pin = row.pop("sha256")
            require(
                row.keys() == {"previous", "kind", "value"}
                and row["previous"] == self.pin
                and digest(row) == pin,
                "changed cycle evidence",
            )
            self.data.append(row)
            self.pin = pin
        require(expected is None or expected == self.pin, "different cycle head")
        if self.data:
            require(digest(self.take("header")) == digest(header), "changed cycle inputs")
        else:
            require(write, "missing cycle")
            self.put("header", header)

    def next(self):
        return self.data[self.index]["kind"] if self.index < len(self.data) else None

    def take(self, kind):
        require(self.next() == kind, "unexpected cycle record")
        self.index += 1
        return self.data[self.index - 1]["value"]

    def put(self, kind, value):
        require(self.next() is None, "cannot overwrite cycle history")
        body = dict(previous=self.pin, kind=kind, value=value)
        self.pin = _publish(self.root, self.index, body)
        self.index += 1


def _advance(payload, receipts, prior, bill, closed):
    require(
        type(closed) is dict and closed.keys() == {"ledger", "task_manifest", "task_sha256"},
        "expected original cumulative leases and pinned task",
    )
    state = dict(closed, screen_ledger=prior["screen_ledger"], previous_account=bill)
    if "ledger" in prior:
        state["previous"] = prior["ledger"]
    checked = budget.account(**payload, receipts=receipts, **state)
    require(
        checked["completed_sections"] == len(receipts)
        and checked["task"] is not None
        and not checked["separation"]["unbound_benchmark_releases"],
        "unreleased engine or missing settlement",
    )
    return state, checked


def _activations(plan, receipt, events, task, seen, *, manifest=None, request=None):
    """Match the independently delivered lifecycle events with every receipt arm."""
    seen.update([digest(plan), task, *plan["preflight"]["settings_sha256"].values()])
    for spec in plan["arms"].values():
        seen.update(v for k, v in spec.items() if k.endswith("_sha256") and type(v) is str)
    arms = list(budget.usage._arms([receipt]))
    require(len(events) == len(arms) > 0, "missing lifecycle events")
    owner = None
    coordinated = evidence.coordinated(plan)
    for event, (_, _, _, arm) in zip(events, arms):
        name = arm["name"]
        require(
            event["schema"] == "switch-rewrite-engine/v1"
            and event["adapter_sha256"] == script_id("switch_rewrite_engine.py")
            and event["task_sha256"] == task
            and event["completed"] is True
            and event["name"] == name,
            "different activation or task",
        )
        start = event["start"]
        replicated = name in coordinated
        require(("replica_binding" in event) == replicated, "unexpected or missing replica binding")
        if replicated:
            from switch_ascend_replica_probe import verify_fixed
            from switch_rewrite_execution import verify_routes

            binding = event["replica_binding"]
            require(
                manifest is not None
                and digest(manifest) == task
                and start["sample_sha256"] not in seen,
                "reused replica sample or missing task",
            )
            verify_fixed(binding, start, manifest, name, expected_request=request)
            require(
                owner is None or digest(owner) == digest(binding["owner"]),
                "changed replica owner inside benchmark section",
            )
            owner = binding["owner"]
            # A different valid TP/PP permutation is still not this worker set.
            coords = dispatch.engine._coordinates(start["ranks"])
            for group in arm["groups"]:
                verify_routes(group, start["config"]["dp"])
                require(
                    dispatch.engine._coordinates(group["execution"]["ranks"]) == coords,
                    "replica rank movement after activation",
                )
        proof = dispatch.engine._launch(
            start,
            plan["arms"][name],
            arm["sample_sha256"],
            plan["preflight"]["settings_sha256"][name],
            seen,
        )
        peaks = dispatch.engine._exit(start, event["end"], seen)
        require(
            arm["activation_sha256"] == proof["activation_sha256"] and peaks == arm["peak_bytes"],
            "different activation identity or peak",
        )
    return owner


def _replica_release(owner, receipt, events, task, lease):
    """Rebuild the digest charged by Settlement.settle, including all arm events."""
    proof = digest([digest([task, digest(receipt)]), list(map(digest, events))])
    require(
        owner is not None
        and lease["lease_sha256"] == digest(owner)
        and lease["start_ns"] == owner["start_ns"]
        and lease["release_sha256"] == digest([digest(owner), proof, lease["end_ns"]]),
        "different replica lease or activation release",
    )


def _request(job, state, bill):
    return dict(
        review_sha256=job["review_sha256"],
        old_best_sha256=job["review"]["old_best"]["evidence_sha256"],
        plan_sha256=bill["plan_sha256"],
        decision_sha256=bill["decision_sha256"],
        task_sha256=state["task_sha256"],
        section=bill["next_section"],
        budget_sha256=digest(bill),
        receipts_sha256=list(map(digest, job["tuning"]["receipts"])),
    )


def _issue(log, job, state, receipts, bill, factory, audit, authorize, timeout_s):
    approved, events = False, []

    def approve(req):
        nonlocal approved
        require(not approved and req["budget_sha256"] == digest(bill), "different dispatch budget")
        pin = authorize(deepcopy(req))
        require(pin == digest(req), "missing exact section authorization")
        log.put("issued", req)
        approved = True
        return pin

    def sink(event):
        require(approved, "audit before authorization")
        log.put("activation", event)
        events.append(deepcopy(event))
        audit(event)

    try:
        receipt = dispatch.collect_next(
            **job,
            **state,
            receipts=receipts,
            timeout_s=timeout_s,
            factory=factory,
            audit=sink,
            authorize=approve,
        )
        require(approved, "missing authorization marker")
        log.put("receipt", receipt)
        return receipt, events
    except Exception:
        log.put("interrupted" if approved else "denied", dict(section=bill["next_section"]))
        return None, events if approved else None


def _quality(log, result, quality, freeze_quality, request, activate, write):
    plan, obs, doc = result["plan"], result["performance"]["observation"], result["evidence"]
    for row in (quality, freeze_quality, request):
        if row is not None:
            for path in (row.get("paths") or {}).values():
                if path:
                    evidence._local(path)
    if log.next() == "quality_started":
        pin = log.take("quality_started")
        if log.next() is None:
            result.update(status="interrupted")
            return
        stored = log.take("quality")
        require(pin == stored["contract_sha256"], "changed quality run")
    elif log.next() == "quality":
        stored = log.take("quality")
    else:
        stored = None
    require(log.next() is None, "unexpected quality suffix")
    if stored is not None:
        require(freeze_quality is None, "quality already collected")
        require(quality is None or digest(_json(quality)) == digest(stored), "changed quality data")
        if request is not None:
            from switch_cycle_quality import freeze

            require(
                digest(freeze(plan, obs, request)) == stored["contract_sha256"]
                and request.get("contract_sha256", stored["contract_sha256"])
                == stored["contract_sha256"],
                "different quality request",
            )
        quality = stored
    elif freeze_quality is not None:
        frozen = evidence.quality.freeze(plan, obs, **freeze_quality)
        doc["freeze_quality"] = _json(freeze_quality)
        result.update(quality_contract=frozen, quality_contract_sha256=digest(frozen))
    elif request is not None:
        import switch_cycle_quality as collector

        check = collector.collect(plan, obs, request)
        result.update(quality=check["quality"])
        if check["quality"]["reason"] == "missing_labels":
            return
        frozen = collector.freeze(plan, obs, request)
        if not request.get("contract_sha256") or activate is None or not write:
            doc["freeze_quality"] = _json(
                {k: v for k, v in request.items() if k != "contract_sha256"}
            )
            result.update(quality_contract=frozen, quality_contract_sha256=digest(frozen))
            return
        pin = digest(frozen)
        require(
            callable(activate) and request["contract_sha256"] == pin, "different quality contract"
        )
        log.put("quality_started", pin)
        try:
            quality = collector.collect(plan, obs, request, activate=activate)["evidence"]
            require(
                quality is not None and quality["contract_sha256"] == pin, "no quality originals"
            )
        except Exception:
            result.update(status="interrupted")
            return
    if quality is not None:
        for path in quality["paths"].values():
            evidence._local(path)
        panel = evidence.quality.assess(plan, obs, quality)
        doc["quality"] = _json(quality)
        if stored is None and write:
            log.put("quality", doc["quality"])
        result.update(
            quality=panel,
            status="quality_veto"
            if panel["veto"]
            else "review_engine_candidate"
            if panel["passed"]
            else "review_quality",
        )


def run(
    folder,
    *,
    job,
    initial,
    settle=None,
    factory=None,
    audit=None,
    authorize=None,
    max_sections=4,
    timeout_s=120,
    expected_sha256=None,
    quality=None,
    freeze_quality=None,
    quality_request=None,
    quality_activate=None,
    advance_concurrent=None,
):
    """Replay all sealed prefixes and attempt at most max_sections fresh authorized sections."""
    require(
        type(initial) is dict
        and initial.keys() == {"task_manifest", "task_sha256", "screen_ledger"}
        and type(max_sections) is int
        and 0 <= max_sections <= 4
        and sum(x is not None for x in (quality, freeze_quality, quality_request)) <= 1,
        "invalid initial register, quality mode or section budget",
    )
    job, state = deepcopy(job), deepcopy(initial)
    payload = dispatch.replay(**job)
    plan = payload["plan"]
    require(
        plan["scope"] == "offline_engine" and plan["preflight"]["engine_inputs_checked"] is True,
        "engine inputs required",
    )
    bill = budget.account(**payload, **state)
    header = dict(
        schema="switch-large-cycle/v1",
        job_sha256=digest(_json(job)),
        initial_sha256=digest(initial),
        payload_sha256=digest(_json(payload)),
        script_sha256=script_id("switch_large_cycle.py"),
    )
    log = _Log(folder, header, expected_sha256, max_sections > 0)
    receipts, seen = [], set()
    replica_activations = []
    result = dict(
        plan=plan,
        status="paused",
        evidence=None,
        performance=evidence.metrics.assess(None, None, None),
        quality=evidence.quality.assess(None, None),
        deployment_permitted=False,
        service_training=False,
    )
    fresh = 0
    while len(receipts) < 4:
        if not bill["eligible_for_review"]:
            result.update(status="blocked")
            break
        denied = log.next() == "denied"
        while log.next() == "denied":
            require(log.take("denied") == dict(section=bill["next_section"]), "wrong denied step")
        if log.next() == "issued":
            req = log.take("issued")
            require(
                digest(req) == digest(_request(job, state, bill)),
                "changed authorization basis",
            )
            events = []
            while log.next() == "activation":
                events.append(log.take("activation"))
            if log.next() in (None, "interrupted"):
                if log.next():
                    log.take("interrupted")
                result.update(status="interrupted")
                break
            receipt = log.take("receipt")
        elif fresh < max_sections:
            require(log.next() is None, "unexpected dispatch suffix")
            require(
                all(callable(f) for f in (settle, factory, audit, authorize)),
                "need trusted engine, auditor, authorizer and settlement source",
            )
            receipt, events = _issue(
                log, job, state, receipts, bill, factory, audit, authorize, timeout_s
            )
            if receipt is None:
                result.update(status="interrupted" if events is not None else "blocked")
                break
            fresh += 1
        else:
            if denied:
                result.update(status="blocked")
            break
        task = state["task_sha256"]
        owner = _activations(
            plan,
            receipt,
            events,
            task,
            seen,
            manifest=state["task_manifest"],
            request=_request(job, state, bill),
        )
        while log.next() == "settlement_failed":
            require(log.take("settlement_failed") == digest(receipt), "different pending receipt")
        prefix = [*receipts, receipt]
        if log.next() == "closed":
            closed = log.take("closed")
            state, bill = _advance(payload, prefix, state, bill, closed)
        else:
            require(log.next() is None, "unexpected settlement suffix")
            if not max_sections or not callable(settle):
                result.update(status="settlement_pending")
                break
            previous = {k: v for k, v in state.items() if k not in ("previous", "previous_account")}
            request = dict(
                section=bill["next_section"],
                plan_sha256=digest(plan),
                receipt=receipt,
                activations=events,
                previous=previous,
                receipts_sha256=list(map(digest, prefix)),
                idempotency_key=digest([state["task_sha256"], digest(receipt)]),
            )
            try:
                closed = deepcopy(settle(deepcopy(request)))
                state, bill = _advance(payload, prefix, state, bill, closed)
            except Exception:
                log.put("settlement_failed", digest(receipt))
                result.update(status="settlement_pending")
                break
            log.put("closed", closed)
        if len(receipts) >= evidence.first_replica_section(plan):
            _replica_release(owner, receipt, events, task, closed["ledger"]["leases"][-1])
            replica_activations.append(events)
        receipts = prefix
        if set(bill["reasons"]) - {"front_failed", "invalid_outputs"}:
            result.update(status="blocked")
            break
        if len(receipts) in (2, 4):
            accounting = {k: v for k, v in payload.items() if k != "plan"}
            accounting.update(state)
            perf = evidence.metrics.assess(plan, receipts, accounting)
            profiles = dict(
                plan["preflight"]["profiles"], new=job["case"], old=job["review"]["old"]
            )
            doc = dict(
                schema=evidence.SCHEMA,
                arms=plan["arms"],
                profiles=profiles,
                receipts=receipts,
                accounting=_json(accounting),
            )
            if replica_activations:
                doc["replica_activations"] = deepcopy(replica_activations)
                evidence.verify_replicas(plan, doc)
            result.update(performance=perf, evidence=doc)
            if not perf["passed"] and perf["status"] != "needs_old_best":
                result.update(status="performance_veto" if perf["veto"] else "review_performance")
                break
    if len(receipts) == 4 and result["performance"]["passed"]:
        pending = _commitment(plan, bill)
        if pending:
            result.update(status="need_concurrent", **pending)
        if not pending or gate.stage(log, result, advance_concurrent, write=max_sections > 0):
            result.update(status="need_quality")
            _quality(
                log,
                result,
                quality,
                freeze_quality,
                quality_request,
                quality_activate,
                max_sections > 0,
            )
    require(log.next() is None, "unused cycle evidence")
    return dict(
        result,
        completed_sections=len(receipts),
        progress_sha256=log.pin,
        next_section=bill["next_section"],
        budget_reasons=bill["reasons"],
    )
