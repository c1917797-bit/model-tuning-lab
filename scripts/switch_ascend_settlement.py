"""Bind reviewed cycle operations to observed leases, clocks and release records.

The scheduler must allocate the physical resources first. These cooperative
locks prevent double admission by local clients sharing its private directory.
"""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import time

import switch_ascend_baseline as baseline
from switch_ascend_lease import Meter, _check
import switch_ascend_profile_settlement as completed
import switch_ascend_recovery as failed
import switch_ascend_resume as resume
from switch_ascend_recovery import verify_failure as verify_failure
import switch_concurrent_link as link
import switch_reprofile_recovery as recovery
import switch_rewrite_budget as budget
import switch_rewrite_concurrent as concurrent
import switch_rewrite_separation as separation
import switch_rewrite_task as task
import switch_rewrite_usage as usage
import switch_screen_prefix as funding
from switch_trial import digest, require
from switch_tuning import bound_sha

_now = time.perf_counter_ns


def _slot(lease, purpose):
    return dict(purpose=purpose, **{k: lease[k] for k in task._SLOT.split()})


class _Session:
    """The owner is inert until launch. Measure in the collector's clock domain."""

    def __init__(self, meter, owner, sample, kind):
        self.meter, self.owner, self.sid, self.kind = meter, owner, sample, kind
        self.stamp = {}

    def __getattr__(self, name):
        return getattr(self.owner, name)

    def launch(self):
        require(not self.stamp, "reused launch")
        self.meter._start(self.kind, self.sid)
        self.stamp.update(start_ns=_now())
        self.owner.launch()

    def state(self):
        self.meter.guard()
        live = self.owner.state()
        self.stamp.setdefault("ready_ns", _now())
        return live

    def release(self):
        self.stamp["close_ns"] = _now()
        actual = self.owner.release()
        self.stamp["end_ns"] = _now()
        require(actual["released"] is True, "missing owner release")
        require(self.meter.pending is None, "previous activation not closed")
        self.meter.pending = (self.kind, self.sid, deepcopy(self.stamp), deepcopy(actual))
        return actual


class Settlement(Meter):
    """Provide the host methods consumed by switch_cycle_engine and switch_large_cycle."""

    def __init__(self, root, *, grant, grant_sha256, approve, allocation=None):
        super().__init__(root, grant=grant, grant_sha256=grant_sha256)
        require(callable(approve), "need independent authorization")
        self.approve = approve
        self.action = self.request = self.pending = self.child = None
        self.profile_event = None
        self.audit_root = None
        self.initial = None
        self.screen_limit = self.baseline_verified = None
        self.concurrent_verified = None
        self.stamps, self.audit_pins = [], []
        if allocation is not None:
            data, pin = allocation
            require(
                pin == digest(data)
                and data == self._initial(data["header"]["rewrite_reserves_sha256"]),
                "different initial screen allocation",
            )
            self.initial = deepcopy(data)

    def _initial(self, book):
        header = dict(
            schema=funding.SCHEMA,
            allocation_sha256=self.grant["allocation_sha256"],
            hardware_sha256=self.grant["hardware_sha256"],
            clock_sha256=self.clock_sha256,
            limit_ns=self.grant["limit_ns"],
            rewrite_reserves_sha256=book,
            diagnostic_sha256=None,
        )
        return dict(header=header, leases=[], screen_failures=[])

    def allocation_for(self, reserves):
        """Freeze only the empty prefix. A recovered study replays its own closures."""
        data = self._initial(digest(reserves))
        cap = baseline.ceiling(self.grant, reserves)
        expected = data
        if "baseline" in self.state:
            expected = baseline.opening(self, data)
            require(self.state["baseline"]["limit_ns"] == cap, "different baseline budget")
        require(
            self.initial in (None, data)
            and self.state.get("source", expected)["header"] == expected["header"],
            "different reviewed price book",
        )
        self.screen_limit = cap
        self.initial = deepcopy(data)
        return data, digest(data)

    def after_baseline(self, allocation, observed):
        return baseline.reconcile(self, allocation, observed)

    recover_baseline = baseline.recover

    @property
    def _source(self):
        return self.state.get("source", self.initial)

    @property
    def _count(self):
        return len(self.grant["resources"])

    def report(self):
        # Child charges are cumulative. Keep their original lease chain separate.
        bill = super().report()
        if "concurrent" in self.state:
            paid = self.state["concurrent"]
            ns = paid["settled_card_ns"]
            bill["by_purpose_card_ns"][concurrent.PURPOSE] = ns
            bill["settled_card_ns"] += ns
            bill["overrun_card_ns"] = max(0, bill["settled_card_ns"] - self.grant["limit_ns"])
            bill["settlements"] += paid["sessions"]
        return bill

    def _concurrent_parent(self, grant, pin):
        self._refresh()
        bill = super().report()
        hold = self.state.get("concurrent_commitment")
        previous = self.state.get("concurrent")
        require(
            hold
            and len(self.state["sections"]) == 4
            and type(grant) is dict
            and not bill["pending"]
            and self.pending is None
            and self.child is None,
            "need four settled sections before concurrent validation",
        )
        _check(grant, pin)
        final = self.state["sections"][-1]["result"]
        manifest = final["task_manifest"]
        paid = [
            _slot(r["lease"], "benchmark")
            for r in self.state["closed"]
            if r["purpose"] == "benchmark"
        ]
        costs = bill["by_purpose_card_ns"]
        require(
            final["task_sha256"] == digest(manifest)
            and manifest["allocation_sha256"] == self.grant["allocation_sha256"]
            and manifest["clock_sha256"] == self.clock_sha256
            and len(paid) == 4
            and paid == manifest["leases"][-4:]
            and all(grant[k] == self.grant[k] for k in ("resources", "hardware_sha256", "scope"))
            and grant["expires_unix_ns"] <= self.grant["expires_unix_ns"]
            and grant["review_sha256"] == hold["concurrent_review_sha256"]
            and grant["limit_ns"] == hold["concurrent_reserve_ns"]
            and grant["limit_ns"] + bill["settled_card_ns"] - costs.get("quality", 0)
            <= self.grant["limit_ns"]
            and (previous is None or previous["grant_sha256"] == pin)
            and all(
                previous
                and previous["status"] == "passed"
                and previous["end_ns"] <= r["lease"]["start_ns"]
                for r in self.state["closed"]
                if r["purpose"] == "quality"
            ),
            "different concurrent grant, parent, charge or quality order",
        )
        return deepcopy(manifest)

    def check_concurrent(self, plan, grant, grant_sha256):
        manifest = self._concurrent_parent(grant, grant_sha256)
        return manifest, link.check_grant(plan, manifest, grant, grant_sha256)

    def reconcile_concurrent(self, plan, proof, *, write):
        """Only a verified append to the same child can replace the cumulative debit."""
        self.concurrent_verified = None
        proof = deepcopy(proof)
        require(
            type(write) is bool
            and type(proof) is dict
            and proof.keys() == {"root", "grant", "grant_sha256", "head_sha256"}
            and type(proof["root"]) is str
            and Path(proof["root"]) == self.root,
            "different concurrent lock directory or proof",
        )
        manifest = self._concurrent_parent(proof["grant"], proof["grant_sha256"])
        head, prior = self.head, self.state.get("concurrent")
        result = link.verify(plan, manifest, proof, previous=prior)
        self._refresh()
        require(
            self.head == head
            and not self.report()["pending"]
            and result["end_ns"] <= _now()
            and not (self.root / (proof["grant"]["allocation_sha256"] + ".busy")).exists(),
            "stale concurrent reconciliation",
        )
        if write and result != prior:
            self.state["concurrent"] = deepcopy(result)
            self._save()
        if (write or result == prior) and result["status"] == "passed":
            self.concurrent_verified = digest(result)
        return result

    def require_concurrent(self, plan, summary):
        self._refresh()
        require(
            self.concurrent_verified is not None
            and self.concurrent_verified == digest(summary) == digest(self.state.get("concurrent"))
            and digest(plan) == self.state["initial"]["task_manifest"]["plan_sha256"],
            "need_concurrent",
        )

    def authorize(self, req):
        """Never grant by hash alone. Recheck the approved action at its actual start."""
        require(
            not self.active and self.pending is None and self.child is None,
            "unsettled previous execution",
        )
        self.action = self.request = None
        self._refresh()
        self.guard()
        require(not self.report()["pending"], "outstanding lease needs reconciliation")
        raw = deepcopy(req)
        action = raw.get("action", "benchmark")
        reviewed = None
        item = raw["request"] if action == "patched_section" else raw
        require(item["review_sha256"] == self.grant["review_sha256"], "wrong review")
        if resume.RETRY in self.state:
            require(action == "reprofile_only", "unconsumed reprofile authorization")
            saved = self.pending_reprofile_retry(raw["request_sha256"], raw["previous_sha256"])
            require(digest(raw) == digest(saved), "different signed retry")
            self.action, self.request = action, saved
            self.last_screen = saved["receipt_sha256"]
            self.admission_head = self.head
            return digest(saved)
        require(
            resume.EXIT not in self.state or self.state[resume.EXIT]["registered"],
            "released reprofile still needs reconciliation",
        )
        if action in ("benchmark", "patched_section"):
            index = len(self.state["sections"])
            latest = self.state["sections"][-1]["result"] if index else self.state["initial"]
            require(
                index < 4
                and item["section"] == list(budget.STEPS[index])
                and item["task_sha256"] == latest["task_sha256"]
                and item["plan_sha256"] == latest["task_manifest"]["plan_sha256"]
                and item["decision_sha256"] == latest["task_manifest"]["decision_sha256"],
                "stale section authorization",
            )
            action = "benchmark"
        elif action == "quality":
            if "concurrent_commitment" in self.state:
                require(
                    self.concurrent_verified is not None
                    and self.concurrent_verified
                    == item.get("concurrent_sha256")
                    == digest(self.state.get("concurrent")),
                    "need_concurrent",
                )
            require(
                len(self.state["sections"]) == 4
                and self.state["initial"]["task_sha256"] == item["task_sha256"]
                and bound_sha(item["contract_sha256"]),
                "quality before complete task",
            )
        else:
            require(
                action in ("baseline", "screen_and_reprofile", "reprofile_only", "open_register")
                and self.initial is not None,
                "need a reviewed allocation",
            )
            if action != "open_register":
                require("initial" not in self.state, "screen after formal handoff")
            if action == "baseline":
                require(
                    self.screen_limit is not None
                    and not self.state["closed"]
                    and "source" not in self.state
                    and "baseline" not in self.state,
                    "baseline requires a fresh allocation and price book",
                )
            elif "baseline" in self.state:
                require(
                    self.baseline_verified == self.state["baseline"]["lease_sha256"]
                    and self._source["header"]["limit_ns"] > 0,
                    "baseline capture unverified or exhausted the screening budget",
                )
            if action == "reprofile_only":
                reviewed = failed.reviewed(
                    self._source, raw, _now(), self.state.get("screen_receipt")
                )
            elif self._source["leases"]:
                parent = self._source["leases"][-1]
                require(
                    recovery.FAILURES not in parent or "reprofile" in parent,
                    "unresolved failed reprofile",
                )
        head = self.head
        require(self.approve(deepcopy(raw)) == digest(raw), "unapproved action")
        if reviewed is not None:
            self._refresh()
            self.guard()
            require(self.head == head and not self.report()["pending"], "stale failure review")
            self.state["source"] = reviewed
            self.state[resume.RETRY] = dict(
                authorization=deepcopy(raw),
                approved_sha256=digest(raw),
                index=self.index + 1,
                exit=self.state.pop(resume.EXIT, None),
            )
            self._save()
        self.action, self.request = action, item
        self.admission_head = self.head
        self.last_screen = raw["receipt_sha256"] if reviewed is not None else None
        self.quality_arms = set()
        return digest(raw)

    def _start(self, kind, sid):
        if kind == "reprofile":
            require(
                self.action in ("screen_and_reprofile", "reprofile_only")
                and self.last_screen is not None
                and self.request["run_id"] == sid
                and self._source["leases"]
                and "reprofile" not in self._source["leases"][-1]
                and _now() >= recovery.cursor(self._source["leases"][-1])
                and self.child is None,
                "unbound reprofile",
            )
        elif kind == "screen":
            require(
                self.action == "screen_and_reprofile" and self.last_screen is None,
                "screen not approved",
            )
        else:
            require(
                kind in ("baseline", "benchmark", "quality") and self.action == kind,
                "wrong execution purpose",
            )
        require(self.pending is None, "unreleased prior arm")
        if self.active is None:
            self._refresh()
            require(self.head == self.admission_head, "stale admission")
            self.stamps, self.audit_pins = [], []
            self.begin(kind, self.request)
        else:
            require(
                kind in ("screen", "benchmark") and self.active["purpose"] == kind,
                "overlapping use",
            )
            self.guard()

    def session(self, owner, name, sid):
        require(
            name in ("old_best", "new_native", "new_optimized") and bound_sha(sid),
            "unknown engine arm",
        )
        return _Session(self, owner, sid, "benchmark")

    def profile(self, owner, run_id):
        return _Session(
            self, owner, run_id, "baseline" if self.action == "baseline" else "reprofile"
        )

    def observe(self, event):
        """Call after private archival. Only audited owner and Rank exits can close an arm."""
        pin = digest(event)
        if "run_id" in event and "releases" in event:
            kind, sid, stamp, owner = self.pending
            ranks, exits = event["activations"], event["releases"]
            require(
                kind in ("baseline", "reprofile")
                and event["run_id"] == sid
                and "ready_ns" in stamp
                and len(ranks) == self._count
                and len(exits) == self._count + 1
                and exits[-1] == owner
                and all(
                    x["run_id"] == sid and x["released"] is True and bound_sha(x["release_sha256"])
                    for x in exits
                )
                and len({x["release_sha256"] for x in exits}) == len(exits)
                and all(
                    a["activation_sha256"] == e["activation_sha256"] for a, e in zip(ranks, exits)
                ),
                "missing profile releases",
            )
            self.pending = None
            if kind == "baseline":
                self.finish(pin, commit=lambda row: baseline.seal(self, row, event))
            else:
                lease = self.finish(pin, commit=lambda row: resume.seal(self, row, event))
            self.admission_head = self.head
            if kind == "baseline":
                self.action = None
            else:
                self.child = lease
                self.profile_event = deepcopy(event)
        elif event.get("schema") == "switch-rewrite-engine/v1":
            kind, sid, stamp, owner = self.pending
            start, end = event["start"], event["end"]
            require(
                kind == "benchmark"
                and event["completed"] is True
                and event["task_sha256"] == self.request["task_sha256"]
                and start["sample_sha256"] == sid == owner["sample_sha256"] == end["sample_sha256"]
                and end["activation_sha256"] == start["activation_sha256"]
                and len(end["ranks"]) == self._count
                and end["released"] is True
                and owner["quiescent"] is True
                and all(
                    r["released"] is True and bound_sha(r["release_sha256"]) for r in end["ranks"]
                )
                and stamp["start_ns"] <= stamp["ready_ns"] <= stamp["close_ns"] <= stamp["end_ns"],
                "missing benchmark release",
            )
            self.stamps.append(
                dict(stamp, sample_sha256=sid, activation_sha256=start["activation_sha256"])
            )
            self.audit_pins.append(pin)
            self.pending = None
        return pin

    @contextmanager
    def screen(self, factory, arm, cfg, sid):
        self._start("screen", sid)
        start = _now()
        with factory(arm, cfg, sid) as proof:
            require(
                proof["sample_id"] == sid and len(proof["rank_proofs"]) == self._count,
                "different screen workers",
            )
            ranks = digest(proof["rank_proofs"])
            yield proof
        end = _now()
        require(
            proof["released"] is True
            and proof["sample_id"] == sid
            and digest(proof["rank_proofs"]) == ranks,
            "missing screen release",
        )
        self.stamps.append(dict(sample_sha256=sid, ranks_sha256=ranks, start_ns=start, end_ns=end))
        self.audit_pins.append(digest(proof))

    def settle_screen(self, req, receipt):
        source = deepcopy(self._source)
        require(
            self.action == "screen_and_reprofile"
            and self.active["purpose"] == "screen"
            and digest(req) == self.request["request_sha256"] == receipt["request_sha256"]
            and not recovery.META.intersection(receipt)
            and req[funding.PREFIX] == digest(source)
            and req["step"] == len(source["leases"])
            and self.stamps
            and [[r["sample_sha256"], r["ranks_sha256"]] for r in self.stamps]
            == [[sid, digest(ranks)] for sid, ranks in separation.identities(receipt)],
            "changed screening receipt or allocation",
        )

        def close(lease):
            source["leases"].append(
                dict(lease, step=req["step"], activations=deepcopy(self.stamps))
            )
            self.state["source"] = deepcopy(source)
            self.state["screen_receipt"] = deepcopy(receipt)

        self.finish(digest([receipt, self.audit_pins]), commit=close)
        self.admission_head = self.head
        self.last_screen = digest(receipt)
        return source, digest(source)

    def failed_reprofile(self, folder, request, prior, authorization):
        source, closed, event = failed.reconcile(self, folder, request, prior, authorization)
        resume.register(self, source)
        return closed, event

    def recover_failed_reprofile(
        self, folder, request, prefix, previous_sha256, *, audit_root=None
    ):
        return resume.recover(self, folder, request, prefix, previous_sha256, audit_root)

    def pending_reprofile_retry(self, request_sha256, previous_sha256):
        return resume.pending(self, request_sha256, previous_sha256, _now())

    def settle_reprofile(self, req, receipt):
        return completed.settle(self, req, receipt)

    def recover_paired_reprofile(self, request, receipt, prefix, previous_sha256, *, commit=False):
        return completed.recover(self, request, receipt, prefix, previous_sha256, commit=commit)

    def register(self, payload):
        self._refresh()
        plan, decision = payload["plan"], payload["decision"]
        p, d = digest(plan), digest(decision)
        require(
            self.action == "open_register"
            and self.request["plan_sha256"] == p
            and self.request["decision_sha256"] == d
            and self.request["limit_ns"] == payload["limit_ns"]
            and self._source["leases"]
            and all(
                a["hardware_sha256"] == self.grant["hardware_sha256"]
                and a["devices"] == self._count
                for a in plan["arms"].values()
            )
            and plan["scope"]
            == ("fixture" if self.grant["scope"] == "cpu_test" else "offline_engine"),
            "unapproved task identity or lease",
        )
        ledger = dict(
            schema="switch-screen-leases/v1",
            plan_sha256=p,
            decision_sha256=d,
            clock_sha256=self.clock_sha256,
            leases=deepcopy(self._source["leases"]),
        )
        slots = []
        for lease in ledger["leases"]:
            slots.append(_slot(lease, "screen"))
            slots.extend(_slot(a, "screen") for a in lease.get(recovery.FAILURES, []))
            if "reprofile" in lease:
                slots.append(_slot(lease["reprofile"], "screen"))
        manifest = dict(
            schema=task.SCHEMA,
            allocation_sha256=self.grant["allocation_sha256"],
            plan_sha256=p,
            price_sha256=digest(payload["price"]),
            hardware_sha256=self.grant["hardware_sha256"],
            clock_sha256=self.clock_sha256,
            limit_ns=self._source["header"]["limit_ns"],
            benchmark_limit_ns=payload["limit_ns"],
            decision_sha256=d,
            screen_ledger_sha256=digest(ledger),
            diagnostic_sha256=None,
            ledger_sha256=None,
            failures_sha256=None,
            leases=slots,
            screen_failures=[],
        )
        initial = dict(task_manifest=manifest, task_sha256=digest(manifest), screen_ledger=ledger)
        bill = budget.account(**payload, **initial)
        require(bill["eligible_for_review"], "unfunded task")
        pending = concurrent.commitment(plan)
        require(
            digest({key: bill.get(key) for key in pending}) == digest(pending),
            "changed concurrent reservation",
        )
        if "initial" in self.state:
            require(self.state["initial"] == initial, "different task already registered")
            require(
                self.state.get("concurrent_commitment", {}) == pending,
                "changed concurrent commitment",
            )
        else:
            require(
                bill["outstanding_ns"] + self.report()["settled_card_ns"] <= self.grant["limit_ns"],
                "insufficient remaining total grant for the protocol",
            )
            self.state["initial"] = deepcopy(initial)
            if pending:
                self.state["concurrent_commitment"] = pending
            self._save()
        self.action = None
        return initial

    def settle(self, request):
        if not self.active:
            self._refresh()
            for item in self.state["sections"]:
                if item["request_sha256"] == digest(request):
                    return deepcopy(item["result"])
            raise ValueError("no matching released section")
        receipt = request["receipt"]
        history = self.state["sections"]
        previous = history[-1]["result"] if history else self.state["initial"]
        expected = dict(previous, screen_ledger=self.state["initial"]["screen_ledger"])
        pins = [row["receipt_sha256"] for row in history] + [digest(receipt)]
        require(
            self.action == "benchmark"
            and self.active["purpose"] == "benchmark"
            and self.pending is None
            and self.stamps
            and request["plan_sha256"] == self.request["plan_sha256"]
            and request["section"] == self.request["section"]
            and digest(expected) == digest(request["previous"])
            and request["idempotency_key"] == digest([previous["task_sha256"], digest(receipt)])
            and request["receipts_sha256"] == pins
            and list(map(digest, request["activations"])) == self.audit_pins,
            "changed benchmark settlement",
        )
        arms = list(usage._arms([receipt]))
        require(len(arms) == len(self.stamps), "missing benchmark activations")
        for (_, _, _, arm), stamp in zip(arms, self.stamps):
            require(
                arm["sample_sha256"] == stamp["sample_sha256"]
                and arm["activation_sha256"] == stamp["activation_sha256"]
                and arm["groups"]
                and all(
                    stamp["ready_ns"]
                    <= g["start_ns"]
                    < max(r["end_ns"] for r in g["requests"])
                    <= stamp["close_ns"]
                    for g in arm["groups"]
                ),
                "arm not inside measured lease",
            )

        def close(lease):
            leases = previous.get("ledger", {}).get("leases", [])
            ledger = dict(
                schema="switch-rewrite-ledger/v1",
                plan_sha256=request["plan_sha256"],
                receipts_sha256=digest(pins),
                clock_sha256=self.clock_sha256,
                leases=[*leases, dict(lease, activations=deepcopy(self.stamps))],
            )
            m = previous["task_manifest"]
            manifest = dict(
                m, ledger_sha256=digest(ledger), leases=[*m["leases"], _slot(lease, "benchmark")]
            )
            result = dict(ledger=ledger, task_manifest=manifest, task_sha256=digest(manifest))
            history.append(
                dict(request_sha256=digest(request), receipt_sha256=digest(receipt), result=result)
            )

        self.finish(digest([request["idempotency_key"], self.audit_pins]), commit=close)
        self.action = None
        return deepcopy(history[-1]["result"])

    @contextmanager
    def quality(self, factory, name, arm, binding):
        require(
            self.action == "quality"
            and binding["clock_sha256"] == self.clock_sha256
            and binding["contract_sha256"] == self.request["contract_sha256"]
            and name in ("new_optimized", "old_best", "new_native")
            and name not in self.quality_arms
            and arm["devices"] == self._count
            and arm["hardware_sha256"] == self.grant["hardware_sha256"],
            "changed quality contract or allocation",
        )
        self._start("quality", name)
        with factory(name, arm, binding) as value:
            active = value[0]
            require(active["start_ns"] >= self.active["start_ns"], "quality started before lease")
            yield value
        require(
            active["released"] is True
            and active["start_ns"] < active["end_ns"] <= _now()
            and bound_sha(active["release_sha256"]),
            "missing quality release",
        )
        self.finish(digest(active))
        self.quality_arms.add(name)
        self.admission_head = self.head
