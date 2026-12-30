"""Worker-owned synchronized profiling callbacks for switch_joint.trial."""

from contextlib import contextmanager
from copy import deepcopy

import switch_reprofile as rp
from switch_trial import digest, require
from switch_tuning import bound_sha


def bind(open_session, *, run_id, identity_sha256, expected_ranks, journal=None):
    """Return one lazy callback set. The caller owns authorization, leases and deadlines."""
    require(
        callable(open_session) and (journal is None or callable(journal)),
        "expected trusted profiler and optional audit sink",
    )
    run = _Run(open_session, run_id, identity_sha256, expected_ranks, journal)
    return dict(profile_activation=run.activate, profile_step=run, profile_capture=run.capture)


def _finish(handles, action):
    """One failed exporter must never prevent cleanup on another rank."""
    reports, errors = [], []
    for handle in handles:
        try:
            reports.append(deepcopy(action(handle)))
        except BaseException as exc:
            errors.append(exc)
            reports.append(None)
    return reports, errors


class _Run:
    def __init__(self, opener, run, identity, count, journal):
        self.opener, self.run, self.identity, self.count = opener, run, identity, count
        self.journal = journal
        self.used = self.capturing = self.active = False
        self.workers, self.exports = [], []
        self.profile_layout = None
        self.failed_frame = self.overlap_failure_sha256 = self.cleanup_error_type = None
        self.after_profile_sha256 = None
        self.index = self.last_end = self.advanced = 0

    @contextmanager
    def activate(self, settings):
        require(not self.used, "profiling callbacks are single use")
        self.used = True
        treatment = digest(settings)
        rp._protocol(self.run, self.identity, treatment, self.count, 1, 1, 2)
        require(
            all(type(settings[k]) is int and settings[k] > 0 for k in ("tp", "dp", "pp"))
            and settings["tp"] * settings["dp"] * settings["pp"] == self.count,
            "profile topology differs from allocation",
        )
        owner = self.owner = self.opener(self.run, deepcopy(settings))
        proof = {}
        try:
            try:
                owner.launch()
            finally:
                self.workers.extend(owner.workers())
            self.front = deepcopy(owner.state())
            state = self.front
            require(
                len(self.workers) == self.count
                and state["run_id"] == self.run
                and state["identity_sha256"] == self.identity
                and state["released"] is False
                and bound_sha(state["clock_sha256"])
                and digest(state["settings"]) == treatment,
                "profile runtime, settings or clock drift",
            )
            self.ranks = [deepcopy(w.state()) for w in self.workers]
            pins = {self.identity, treatment, state["clock_sha256"]}
            for i, rank in enumerate(self.ranks):
                pin = rank["activation_sha256"]
                require(
                    type(rank["rank"]) is int
                    and rank["rank"] == i
                    and type(rank["device"]) is int
                    and rank["device"] >= 0
                    and rank["run_id"] == self.run
                    and rank["identity_sha256"] == self.identity
                    and rank["treatment_sha256"] == treatment
                    and rank["clock_sha256"] == state["clock_sha256"]
                    and rank["profiling"] is False
                    and bound_sha(pin)
                    and pin not in pins,
                    "unbound profiling worker",
                )
                pins.add(pin)
            layout = getattr(owner, "capture_layout", None)
            if layout is not None:
                self.profile_layout = deepcopy(layout(self.ranks))
            proof.update(
                identity_sha256=state["identity_sha256"],
                treatment_sha256=digest(state["settings"]),
                released=state["released"],
            )
            self.active = True
            yield proof
        finally:
            self.active = False
            exits, errors = _finish([*self.workers, owner], lambda h: h.release())
            if self.journal is not None:
                self.journal(
                    deepcopy(
                        dict(
                            run_id=self.run,
                            activations=getattr(self, "ranks", []),
                            exports=self.exports,
                            releases=exits,
                            **({"layout": self.profile_layout} if self.profile_layout else {}),
                            **(
                                {"after_profile_sha256": self.after_profile_sha256}
                                if self.after_profile_sha256
                                else {}
                            ),
                            **(
                                {"overlap_failure_sha256": self.overlap_failure_sha256}
                                if self.overlap_failure_sha256
                                else {}
                            ),
                        )
                    )
                )
            if errors:
                raise errors[0]
            if proof:
                require(
                    all(
                        r["run_id"] == self.run
                        and r["released"] is True
                        and bound_sha(r["release_sha256"])
                        and r["release_sha256"] not in pins
                        for r in exits
                    )
                    and len({r["release_sha256"] for r in exits}) == len(exits)
                    and all(
                        r["activation_sha256"] == a["activation_sha256"]
                        for r, a in zip(exits, self.ranks)
                    ),
                    "profile release unverified",
                )
                proof["released"] = exits[-1]["released"]

    def _guard(self):
        require(
            self.active
            and digest(self.owner.state()) == digest(self.front)
            and all(
                digest(w.state()) == digest(dict(a, profiling=self.capturing))
                for w, a in zip(self.workers, self.ranks)
            ),
            "profiling state changed",
        )

    def __call__(self, run_id, phase, index):
        require(
            self.active
            and run_id == self.run
            and index == self.index
            and (
                phase in ("prefill", "decode")
                or (phase == "mixed" and self.profile_layout is not None)
                if self.capturing
                else phase == "warmup"
            ),
            "wrong profile step",
        )
        self._guard()
        # A single coordinated submission, never serial per-rank work.
        self.owner.step(run_id, phase, index)
        rows = []
        for w, rank in zip(self.workers, self.ranks):
            window = deepcopy(w.read_window(index))
            require(
                window.pop("activation_sha256") == rank["activation_sha256"]
                and window.pop("clock_sha256") == rank["clock_sha256"]
                and window["rank"] == rank["rank"]
                and window["device"] == rank["device"]
                and window["run_id"] == run_id
                and window["phase"] == phase
                and window["step"] == index,
                "wrong local rank window",
            )
            rows.append(window)
        self._guard()
        issue = "asynchronous or overlapping profile steps"
        require(self.last_end <= min(r["start_ns"] for r in rows), issue)
        overlaps = max(r["start_ns"] for r in rows) < min(r["end_ns"] for r in rows)
        if not overlaps:
            # Retain this frame only after every live worker and clock was checked.
            # It must never advance the profiler or enter the accepted prefix.
            try:
                cfg = self.profile_layout["settings"]
                rp.sync.check_replica_skew(cfg["tp"], cfg["dp"], rows)
            except (KeyError, TypeError, ValueError):
                raise ValueError(issue) from None
            self.failed_frame = deepcopy(rows)
            raise ValueError(issue)
        self.last_end = max(r["end_ns"] for r in rows)
        self.index += 1
        return rows

    def overlap_receipt(self, record, layout, windows):
        """Bind only a verified cross-replica failure to this activation's release audit."""
        proof = dict(
            schema=rp.OVERLAP_SCHEMA,
            reason="cross_replica_skew",
            plan_sha256=digest(record["plan"]),
            layout=layout,
            windows=[*windows, self.failed_frame],
        )
        if self.cleanup_error_type is not None:
            proof["cleanup_error_type"] = self.cleanup_error_type
        candidate = dict(record, overlap_failure=proof)
        try:
            rp.verify_overlap_failure(dict(candidate, receipt_sha256=digest(candidate)))
            require(
                self.index == len(windows)
                and digest(layout) == digest(self.profile_layout)
                and layout["clock_sha256"] == self.front["clock_sha256"]
                and all(
                    digest(worker) == digest({k: active[k] for k in worker})
                    for worker, active in zip(layout["ranks"], self.ranks)
                ),
                "different failed profile workers",
            )
        except (ValueError, KeyError, TypeError):
            # A malformed or locally disjoint frame remains an ordinary failure.
            return None
        self.overlap_failure_sha256 = digest(proof)
        return proof

    def profile_collected(self, record):
        """Only the completed collector can bind the analyzed profile to the exit journal."""
        pin = record["profile"]["evidence_sha256"]
        require(
            self.active
            and not self.capturing
            and self.after_profile_sha256 is None
            and self.failed_frame is None
            and record["status"] == "collected"
            and record["plan"]["run_id"] == self.run
            and record["plan"]["identity_sha256"] == self.identity
            and record["plan"]["treatment_sha256"] == digest(self.front["settings"])
            and self.advanced == self.index == len(record["windows"])
            and digest(record.get("layout")) == digest(self.profile_layout)
            and [r["csv_sha256"] for r in self.exports] == record["raw_sha256"]
            and bound_sha(pin),
            "different completed profile or rank exports",
        )
        self.after_profile_sha256 = pin

    def step(self):
        """switch_reprofile calls this once after each validated non-warmup window."""
        self._guard()
        require(self.capturing and self.advanced + 1 == self.index, "profiler step drift")
        for w in self.workers:
            w.capture_step()
        self.advanced = self.index
        self._guard()

    @contextmanager
    def capture(self, raw, run_id, expected_ranks):
        require(
            self.active
            and self.index
            and not self.capturing
            and not self.exports
            and run_id == self.run
            and expected_ranks == self.count,
            "wrong profile export",
        )
        self._guard()
        opened = []
        try:
            for i, worker in enumerate(self.workers):
                target = raw / f"rank-{i}"
                target.mkdir()
                opened.append(worker)
                worker.start_capture(target)
            self.capturing = True
            self.advanced = self.index
            self._guard()
            yield self
            require(self.advanced == self.index, "incomplete profiler step")
        finally:
            self.exports, errors = _finish(opened, lambda w: w.stop_capture())
            self.capturing = False
            if errors:
                if self.failed_frame is None or not all(isinstance(e, Exception) for e in errors):
                    raise errors[0]
                # The truncated run can fail CSV export too. Keep the original error.
                error = type(errors[0])
                self.cleanup_error_type = (
                    error.__name__ if error.__module__ == "builtins" else "Exception"
                )
        self._guard()
        seen = set()
        for i, (entry, rank) in enumerate(zip(self.exports, self.ranks)):
            require(
                entry["activation_sha256"] == rank["activation_sha256"]
                and entry["run_id"] == self.run
                and entry["rank"] == i
                and entry["closed"] is True
                and bound_sha(entry["csv_sha256"])
                and entry["csv_sha256"] not in seen,
                "invalid or repeated raw rank export",
            )
            seen.add(entry["csv_sha256"])
            files = list((raw / f"rank-{i}").rglob("*.csv"))
            for family in rp.profile.ms.FAMILIES:
                found = [p for p in files if p.name.lower().startswith(family)]
                if found:
                    break
            require(
                len(found) == 1
                and found[0].resolve() == found[0].absolute()
                and found[0].stat().st_size <= 512 * 1024**2
                and rp.profile._sha(found[0]) == entry["csv_sha256"],
                "task CSV differs from worker export",
            )
        # switch_reprofile owns raw parsing, completeness checks and before/after comparison.
