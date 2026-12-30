"""Resume a released, paid profiling failure without repeating its parent screen."""

from copy import deepcopy
import uuid

import switch_joint as joint
import switch_reprofile_recovery as recovery
import switch_screen_reprofile as pricing
from switch_trial import digest, require
from switch_tuning import bound_sha


def review_input(log, review, expected, allocation, max_trials):
    """A review applies only to the externally pinned, still pending tail."""
    if review is None:
        return None
    require(
        allocation is not None
        and max_trials > 0
        and bound_sha(expected)
        and log.pin == expected
        and log.data
        and log.data[-1]["kind"] in ("reprofile_failed", "reprofile_retry")
        and type(review) in (tuple, list)
        and len(review) == 2
        and type(review[0]) is dict
        and digest(review[0]) == review[1]
        and review[0].get("allow_retry") is True,
        "need the pinned failed cycle and independent retry review",
    )
    return deepcopy(review[0])


def _original(folder, source, record, request, phase, review=None):
    from switch_ascend_settlement import verify_failure

    closed = record["closed"]
    require(
        digest(joint.load(folder / "request.json")) == digest(request)
        and not (folder / "paired.json").exists()
        and not (folder / "decision.json").exists(),
        "changed failed trial or already completed reprofile",
    )
    updated, receipt, pin = recovery.recover(
        folder, source, digest(source), closed, digest(closed), review
    )
    last = updated["leases"][-1][recovery.FAILURES][-1]
    incident = last["incident"]
    require(
        incident["released"] is True and incident["reprofile_phase"] == phase,
        "unreleased or different capture",
    )
    verify_failure(record["event"], closed, incident, record["authorization"])
    return updated, receipt, pin


class Capture:
    """One screening decision, with zero or more separately charged capture attempts."""

    def __init__(self, path, case, request, prefix, phase, rerank):
        self.case = case
        self.base = self.folder = path
        self.request, self.prefix, self.phase = request, prefix, phase
        self.rerank = rerank
        self.source = self.receipt = self.approval = self.operator = None
        self.pair = self.recovered_step = None

    def _pending(self, record, source, report):
        updated, receipt, pin = _original(self.folder, source, record, self.request, self.phase)
        plan = self.rerank(updated, receipt)
        require(
            plan["action"] == "reprofile_review"
            and plan["requests"][-1] == self.request
            and "request" not in plan["decision"],
            "unverified failed screen history",
        )
        parent = updated["leases"][-1]
        entry = parent[recovery.FAILURES][-1]
        incident = entry["incident"]
        reason = ((incident["collector"] or {}).get("overlap_failure") or {}).get("reason")
        return dict(
            report,
            action="reprofile_review",
            remaining=0,
            reprofile_failure=dict(
                attempt_sha256=pin,
                request_sha256=digest(self.request),
                incident_sha256=incident["incident_sha256"],
                phase=self.phase,
                stage=incident["stage"],
                error_type=incident["error_type"],
                reason=reason,
                count=len(parent[recovery.FAILURES]),
                end_ns=entry["end_ns"],
                clock_sha256=entry["clock_sha256"],
                failed_card_ns=recovery.failed_ns(parent),
                allocation_sha256=digest(updated),
                receipt_sha256=digest(receipt),
            ),
        )

    def failed(self, runtime, log, report, auth, closed_screen):
        """The runtime already closed the child. Never synthesize a lease or finish twice."""
        source = self.source
        if source is None:
            source, pin = closed_screen
            require(
                digest(source) == pin
                and digest(dict(source, leases=source["leases"][:-1])) == digest(self.prefix),
                "different paid screen prefix",
            )
        closed, event = runtime.failed_reprofile(
            self.folder, deepcopy(self.request), deepcopy(source), deepcopy(auth)
        )
        row = dict(
            authorization=auth,
            operator_review=self.operator,
            screen=source["leases"][-1] if self.source is None else None,
            closed=closed,
            event=event,
        )
        outcome = self._pending(row, source, report)
        log.put("reprofile_failed", row)
        return dict(outcome, screen_sha256=log.pin)

    def _prior(self, row, previous, common):
        auth = row["authorization"]
        require(row["operator_review"] == self.operator, "changed operator review")
        if self.source is None:
            require(
                self.prefix is not None
                and auth["action"] == "screen_and_reprofile"
                and auth["previous_sha256"] == previous
                and all(auth[k] == v for k, v in common.items())
                and row["screen"] is not None,
                "different failed screening permission",
            )
            return dict(self.prefix, leases=[*self.prefix["leases"], row["screen"]])
        require(
            digest(auth) == digest(self.approval) and row["screen"] is None,
            "changed retry or repeated screening",
        )
        return self.source

    def _recover_pair(self, runtime, log, common):
        """Preview an actual completed charge. Do not repair either ledger before reranking."""
        from switch_query_rewrite import _load

        folder = self.folder
        names = (
            "paired.json",
            "request.json",
            "stream.json",
            "reprofile-start.json",
            "after/receipt.json",
        )
        require(
            not folder.is_symlink()
            and not (folder / "after").is_symlink()
            and all((folder / k).is_file() and not (folder / k).is_symlink() for k in names)
            and not (folder / "reprofile-incident.json").exists()
            and not (folder / "reprofile-incident.json").is_symlink(),
            "missing or conflicting paid profile originals",
        )
        receipt, request, pending, start, after = [_load(folder / name) for name in names]
        require(
            digest(request) == digest(self.request)
            and receipt["reprofile_phase"] == self.phase
            and pending.pop(recovery.PENDING) is True
            and recovery.raw(receipt) == recovery.raw(pending)
            and (self.receipt is None or digest(pending) == digest(self.receipt)),
            "different completed stream or capture phase",
        )
        previous = log.data[log.index - 1]["previous"]
        proof = runtime.recover_paired_reprofile(
            request, receipt, deepcopy(self.source or self.prefix), previous, commit=False
        )
        row = dict(proof, operator_review=self.operator)
        source = self._prior(row, previous, common)
        run_id = row["authorization"]["run_id"]
        pricing.extension(row["closed"], digest(source))
        require(
            after["plan"]["run_id"] == run_id
            and start == recovery.mark(request, pending, run_id, self.phase, digest(source))
            and not pricing.admission(
                self.case, request, self.rerank(source, pending), runtime.settle_reprofile
            )["reason"],
            "different or unfunded paid capture",
        )
        self.pair = dict(previous=previous, proof=digest(proof))
        return dict(
            request_sha256=digest(request),
            operator_review=self.operator,
            receipt_sha256=digest(receipt),
            paired=True,
            after_events=str(runtime.events(folder / "after"))
            if "after_attribution_sha256" in receipt
            else None,
            closed=row["closed"],
            stop=None,
        )

    def register_pair(self, runtime, receipt, updated):
        from switch_query_rewrite import _load

        decision = self.folder / "decision.json"
        require(
            updated["after"] is not None
            and updated["after"]["evidence_sha256"] == receipt["after_profile_sha256"]
            and not decision.is_symlink()
            and (not decision.exists() or digest(_load(decision)) == updated["result_sha256"]),
            "different paid decision or paired profile",
        )
        committed = runtime.recover_paired_reprofile(
            deepcopy(self.request),
            deepcopy(receipt),
            deepcopy(self.source or self.prefix),
            self.pair["previous"],
            commit=True,
        )
        require(digest(committed) == self.pair["proof"], "changed paid profile during replay")

    def _interrupted(self, log, runtime, report, common, reconcile):
        """Reconcile a pinned tail only with a released incident and independent ledger."""
        path = self.folder / "reprofile-incident.json"
        recover = getattr(runtime, "recover_failed_reprofile", None)
        hold = dict(report, action="interrupted", screen_sha256=log.pin)
        if (
            reconcile
            and self.prefix is not None
            and (self.folder / "paired.json").is_file()
            and callable(getattr(runtime, "recover_paired_reprofile", None))
        ):
            self.recovered_step = self._recover_pair(runtime, log, common)
            return None
        if not (
            reconcile
            and self.prefix is not None
            and callable(recover)
            and not self.folder.is_symlink()
            and path.is_file()
            and not path.is_symlink()
            and joint.load(path).get("released") is True
        ):
            return hold
        previous = log.data[log.index - 1]["previous"]
        row = recover(
            self.folder, deepcopy(self.request), deepcopy(self.source or self.prefix), previous
        )
        if row is None:
            return hold
        row = dict(row, operator_review=self.operator)
        source = self._prior(row, previous, common)
        status = self._pending(row, source, report)
        log.put("reprofile_failed", row)
        return dict(status, screen_sha256=log.pin)

    def _launch(self, runtime, log, marker, *, recorded):
        require(
            not self.folder.exists()
            and not self.folder.is_symlink()
            and not marker.exists()
            and not marker.is_symlink(),
            "existing retry directory or reservation",
        )
        auth = self.approval
        require(runtime.authorize(deepcopy(auth)) == digest(auth), "unapproved reprofile")
        if callable(getattr(runtime, "bind_trial", None)):
            runtime.bind_trial(deepcopy(self.request))
        if not recorded:
            log.put("reprofile_retry", auth)

    def replay(self, log, runtime, report, common, review, can_launch, timeout_s, *, reconcile):
        """Consume every old failure and retry. A missing result never implies a release."""
        lookup = getattr(runtime, "pending_reprofile_retry", None)
        while log.next() == "reprofile_failed":
            previous = log.data[log.index - 1]["previous"]
            record = log.take("reprofile_failed")
            source = self._prior(record, previous, common)
            status = self._pending(record, source, report)
            recorded = log.next() is not None
            if recorded:
                previous = log.data[log.index]["previous"]
                stored = log.take("reprofile_retry")
                selected = stored["failure_review"]
            else:
                if review is None or not can_launch:
                    return status
                previous = log.pin
                stored = lookup(digest(self.request), previous) if callable(lookup) else None
                selected = review
            run_id = stored["run_id"] if stored is not None else uuid.uuid4().hex
            updated, stream, attempt = _original(
                self.folder, source, record, self.request, self.phase, selected
            )
            plan = self.rerank(updated, stream)
            req = recovery.retry_request(plan, [stream], updated, run_id, self.phase)
            require(digest(req) == digest(self.request), "retry changed screen request")
            gate = pricing.admission(self.case, req, plan, runtime.settle_reprofile)
            if gate["reason"]:
                require(stored is None, "recorded retry no longer fits its budget")
                return dict(status, action=gate["reason"], reprofile=gate)
            auth = dict(
                common,
                action="reprofile_only",
                phase=self.phase,
                attempt_sha256=attempt,
                failure_review=selected,
                source_sha256=digest(updated),
                receipt_sha256=digest(stream),
                run_id=run_id,
                timeout_s=stored["timeout_s"] if recorded else timeout_s,
                previous_sha256=previous,
            )
            if stored is not None:
                require(digest(auth) == digest(stored), "changed reprofile authorization")
            self.source, self.receipt, self.approval = updated, stream, auth
            n = len(updated["leases"][-1][recovery.FAILURES])
            self.folder = self.base.with_name(f"{self.base.name}.reprofile-{n:04d}")
            marker = recovery.retry_marker(self.base.parent / "attempts", self.request, updated)
            if not recorded:
                self._launch(runtime, log, marker, recorded=False)
                return None
            if log.next() is None and not marker.exists() and not marker.is_symlink():
                # No result and no reservation. Only the exact unused approval
                # on the current host ledger can cross this interruption.
                if review is None or not can_launch or not callable(lookup):
                    return dict(status, action="interrupted", screen_sha256=log.pin)
                require(
                    reconcile
                    and digest(selected) == digest(review)
                    and digest(timeout_s) == digest(auth["timeout_s"])
                    and digest(lookup(digest(self.request), previous)) == digest(auth),
                    "missing or changed pending retry approval",
                )
                self._launch(runtime, log, marker, recorded=True)
                return None
            require(
                marker.is_file()
                and not marker.is_symlink()
                and marker.read_text(encoding="ascii") == digest(updated) + "\n",
                "missing or different reprofile reservation",
            )
        if log.next() is None:
            return self._interrupted(log, runtime, report, common, reconcile)
        return None

    def verify_result(self, step, receipt):
        require(digest(step["operator_review"]) == digest(self.operator), "changed operator review")
        if self.source is None:
            require(
                recovery.PIN not in receipt
                and (
                    not step["closed"] or recovery.FAILURES not in step["closed"][0]["leases"][-1]
                ),
                "missing reprofile failure and retry history",
            )
            return
        pricing.extension(step["closed"], digest(self.source))
        mark = recovery.mark(
            self.request, self.receipt, self.approval["run_id"], self.phase, digest(self.source)
        )
        require(
            step["paired"] is True
            and step["operator_review"] == self.operator
            and joint.load(self.folder / "reprofile-start.json") == mark
            and joint.load(self.folder / "stream.json")
            == dict(self.receipt, reprofile_pending=True)
            and recovery.raw(receipt) == recovery.raw(self.receipt)
            and receipt[recovery.PIN] == self.receipt[recovery.PIN]
            and joint.load(self.folder / "after" / "receipt.json")["plan"]["run_id"]
            == self.approval["run_id"],
            "different successful retry or screened stream",
        )
