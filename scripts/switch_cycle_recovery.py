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
        and log.data[-1]["kind"] == "reprofile_failed"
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

    def replay(self, log, runtime, report, common, review, can_launch, timeout_s):
        """Consume every old failure and retry. A missing result never implies a release."""
        while log.next() == "reprofile_failed":
            marker = log.data[log.index - 1]
            record = log.take("reprofile_failed")
            auth = record["authorization"]
            if self.source is None:
                require(
                    self.prefix is not None
                    and auth["action"] == "screen_and_reprofile"
                    and auth["previous_sha256"] == marker["previous"]
                    and all(auth[k] == v for k, v in common.items())
                    and record["screen"] is not None,
                    "different failed screening permission",
                )
                self.operator = record["operator_review"]
                source = dict(self.prefix, leases=[*self.prefix["leases"], record["screen"]])
            else:
                require(
                    auth == self.approval
                    and record["screen"] is None
                    and record["operator_review"] == self.operator,
                    "changed retry or repeated screening",
                )
                source = self.source
            status = self._pending(record, source, report)
            if log.next() is None:
                if review is None or not can_launch:
                    return status
                previous = log.pin
                new = True
                run_id = uuid.uuid4().hex
                selected = review
            else:
                previous = log.data[log.index]["previous"]
                stored = log.take("reprofile_retry")
                new = False
                run_id = stored["run_id"]
                selected = stored["failure_review"]
            updated, stream, attempt = _original(
                self.folder, source, record, self.request, self.phase, selected
            )
            plan = self.rerank(updated, stream)
            req = recovery.retry_request(plan, [stream], updated, run_id, self.phase)
            require(digest(req) == digest(self.request), "retry changed screen request")
            gate = pricing.admission(self.case, req, plan, runtime.settle_reprofile)
            if gate["reason"]:
                require(new, "recorded retry no longer fits its budget")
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
                timeout_s=timeout_s if new else stored["timeout_s"],
                previous_sha256=previous,
            )
            self.source, self.receipt, self.approval = updated, stream, auth
            n = len(updated["leases"][-1][recovery.FAILURES])
            self.folder = self.base.with_name(f"{self.base.name}.reprofile-{n:04d}")
            marker = recovery.retry_marker(self.base.parent / "attempts", self.request, updated)
            if new:
                require(
                    not self.folder.exists()
                    and not self.folder.is_symlink()
                    and not marker.exists()
                    and not marker.is_symlink(),
                    "existing retry directory or reservation",
                )
                require(runtime.authorize(deepcopy(auth)) == digest(auth), "unapproved reprofile")
                if callable(getattr(runtime, "bind_trial", None)):
                    runtime.bind_trial(deepcopy(self.request))
                log.put("reprofile_retry", auth)
                return None
            require(digest(auth) == digest(stored), "changed reprofile authorization")
            if log.next() is not None:
                require(
                    marker.is_file()
                    and not marker.is_symlink()
                    and marker.read_text(encoding="ascii") == digest(updated) + "\n",
                    "missing or different reprofile reservation",
                )
        if log.next() is None:
            return dict(report, action="interrupted")
        return None

    def verify_result(self, step, receipt):
        if self.source is None:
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
