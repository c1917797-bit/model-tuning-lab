"""Own one local, authorized engine session per arm, using explicit worker handles."""

from contextlib import nullcontext
from copy import deepcopy
import time

import switch_rewrite_engine as adapter
import switch_rewrite_execution as execution
import switch_rewrite_vllm as vllm
from switch_trial import digest, require
from switch_tuning import bound_sha


_STATE = (adapter._WORKER - {"before_sha256"}) | {"state_sha256", "patch_sha256"}
_EXIT = {"rank", "activation_sha256", "released", "release_sha256", "peak_bytes"}


class SynchronousSteps:
    """Opt in only for adapters that audit every physical step before exposing any output."""

    def watch_steps(self, review):
        """Return a context providing a predicate for outputs of the last audited step."""
        raise NotImplementedError


def make_factory(open_session, *, patch_sha256=None, journal=None):
    """Build the factory for switch_rewrite_engine.collect_next. No session is started here."""
    require(
        callable(open_session)
        and (patch_sha256 is None or bound_sha(patch_sha256))
        and (journal is None or callable(journal)),
        "need trusted session factory and optional reviewed patch",
    )

    def factory(name, sample_sha256):
        require(
            name in ("old_best", "new_native", "new_optimized") and bound_sha(sample_sha256),
            "unknown arm or sample",
        )
        patch = patch_sha256 if name == "new_optimized" else None
        return _Handle(open_session(name, sample_sha256), sample_sha256, patch, journal)

    return factory


class _Handle:
    def __init__(self, owner, sample, patch, journal):
        self.owner, self.sample, self.patch, self.journal = owner, sample, patch, journal
        self.close = owner.release
        require(callable(self.close), "missing owner release")
        self.workers, self.before, self.active, self.modified = [], [], [], []
        self.started = self.closed = False
        self.group = 0
        self.deadline = None

    def start(self):
        require(not self.started and not self.closed, "session reuse")
        self.started = True
        try:
            self.owner.launch()
        finally:
            # The owner also exposes the partial worker set if launch fails.
            self.workers.extend(self.owner.workers())
        require(self.workers, "no live engine workers")
        for i, worker in enumerate(self.workers):
            snap = deepcopy(worker.state())
            require(
                snap.keys() == _STATE
                and type(snap["rank"]) is int
                and snap["rank"] == i
                and snap["sample_sha256"] == self.sample
                and snap["patch_sha256"] is None
                and snap["quiescent"] is True
                and bound_sha(snap["state_sha256"])
                and callable(worker.release),
                "worker not isolated or already patched",
            )
            self.before.append(snap)
        if self.patch is not None:
            require(
                all(callable(w.enable_patch) and callable(w.disable_patch) for w in self.workers),
                "missing worker patch or rollback",
            )
            for worker in self.workers:
                # Arm rollback before calling the extension, even if it raises mid-install.
                self.modified.append(worker.disable_patch)
                worker.enable_patch(self.patch)
        self.front = deepcopy(self.owner.state())
        require(
            self.front.keys() == adapter._START - {"activation_sha256", "ranks"}
            and self.front["sample_sha256"] == self.sample,
            "unknown engine state",
        )
        ranks = []
        for worker, prior in zip(self.workers, self.before):
            current = deepcopy(worker.state())
            require(
                current.keys() == _STATE
                and current["patch_sha256"] == self.patch
                and bound_sha(current["state_sha256"])
                and (current["state_sha256"] != prior["state_sha256"]) == bool(self.patch)
                and all(current[k] == prior[k] for k in adapter._COORDS),
                "unconfirmed worker state or treatment",
            )
            self.active.append(current)
            row = {k: current[k] for k in adapter._WORKER - {"before_sha256"}}
            ranks.append(dict(row, before_sha256=prior["state_sha256"]))

        # The aggregate binds the actual engine and independently read workers.
        # The checked plan never enters the session factory.
        self.live = dict(deepcopy(self.front), ranks=ranks)
        self.live["activation_sha256"] = digest(self.live)
        self.mtp = self.front["config"]["mtp"]
        stops = tuple(self.owner.stop_ids)
        contract = self.front["arm"].get("stop_contract")
        if contract is not None:
            require(digest(stops) == digest(contract["stop_ids"]), "stop IDs differ from runtime")
        owner = self.owner
        engine = owner.engine
        self.measured = engine if isinstance(engine, SynchronousSteps) else None
        if self.mtp:
            self.stream = vllm._bind(
                engine, owner.sampling_factory, owner.encode, self.sample, stops, self._step
            )
        else:
            self.stream = vllm.bind(
                engine,
                owner.sampling_factory,
                encode=owner.encode,
                sample_sha256=self.sample,
                stop_ids=stops,
            )
        return self.live

    def _step(self, slot, count):
        require(1 <= count <= 1 + self.mtp, "unbounded speculative step")
        self.increments[slot].append(count)

    def _guard(self, *, idle):
        require(not self.closed and time.perf_counter_ns() < self.deadline, "expired arm")
        state = self.owner.state()
        quiet = state["quiescent"]
        require(
            (quiet is True or (not idle and quiet is False))
            and digest(dict(state, quiescent=True)) == digest(self.front),
            "effective engine state changed",
        )
        self.live["quiescent"] = quiet

    def generate(self, texts, options, deadline_ns):
        require(self.deadline is None, "previous group has no worker evidence")
        self.deadline = deadline_ns
        self._guard(idle=True)
        self.increments = [[] for _ in texts]
        stream = self.stream(texts, options, deadline_ns)
        # A synchronous step can yield multiple slots, speculative tokens and finishes.
        # Keep the per-event deadline, but do expensive state RPCs only at step boundaries.
        watch = (
            self.measured.watch_steps(lambda: self._guard(idle=False))
            if self.measured is not None
            else nullcontext()
        )
        with watch as checked:
            try:
                for event in stream:
                    if self.measured is None:
                        self._guard(idle=False)
                    else:
                        require(
                            not self.closed
                            and time.perf_counter_ns() < self.deadline
                            and self.owner.engine is self.measured
                            and checked(),
                            "expired arm or unaudited engine step",
                        )
                    yield event
            finally:
                stream.close()
        self._guard(idle=True)

    def read_execution(self, index):
        require(self.deadline is not None and index == self.group, "out-of-order rank trace")
        rows = []
        for worker, current in zip(self.workers, self.active):
            self._guard(idle=True)
            require(digest(worker.state()) == digest(current), "worker state changed")
            require(time.perf_counter_ns() < self.deadline, "expired worker scan")
            packet = deepcopy(worker.read_execution(index))
            require(
                time.perf_counter_ns() < self.deadline
                and digest(worker.state()) == digest(current),
                "expired or changed worker",
            )
            row = packet["rank"]
            require(
                packet.keys() == {"sample_sha256", "group_index", "activation_sha256", "rank"}
                and packet["sample_sha256"] == current["sample_sha256"]
                and packet["activation_sha256"] == current["activation_sha256"]
                and type(packet["group_index"]) is int
                and packet["group_index"] == index
                and all(row[k] == current[k] for k in adapter._COORDS),
                "stale or foreign scheduler data",
            )
            if self.mtp:
                observed = {}
                for step in row["steps"]:
                    for slot, _, _, out in step["slots"]:
                        if out:
                            observed.setdefault(slot, []).append(out)
                require(
                    all(counts == self.increments[i] for i, counts in observed.items()),
                    "buffered or split speculative output",
                )
            rows.append(row)
        self._guard(idle=True)
        self.group += 1
        self.deadline = None
        # The collector's execution.check_group replays every stream, input
        # fingerprint, worker clock, slot, chunk and draft width before reuse.
        return dict(
            schema=execution.SCHEMA,
            sample_sha256=self.live["sample_sha256"],
            activation_sha256=self.live["activation_sha256"],
            group_index=index,
            ranks=rows,
        )

    def release(self):
        require(not self.closed, "session already closed")
        self.closed = True
        failures, exits = [], []

        def attempt(fn):
            try:
                return fn()
            except BaseException as exc:
                failures.append(exc)

        for undo in reversed(self.modified):
            attempt(undo)
        for worker in self.workers:
            restored = attempt(lambda: deepcopy(worker.state()))
            report = attempt(lambda: deepcopy(worker.release()))
            exits.append((restored, report))
        owner = attempt(self.close)
        if self.journal is not None:
            self.journal(
                deepcopy(
                    dict(
                        sample_sha256=self.sample,
                        patch_sha256=self.patch,
                        before=self.before,
                        active=self.active,
                        exits=exits,
                        owner=owner,
                        errors=[type(e).__name__ for e in failures],
                    )
                )
            )
        if failures:
            raise failures[0]
        if not hasattr(self, "live"):
            return None  # preserve an earlier startup exception
        require(
            owner.keys() == {"sample_sha256", "released", "quiescent"}
            and owner["sample_sha256"] == self.sample
            and owner["released"] is True
            and owner["quiescent"] is True,
            "owner release unverified",
        )
        ranks = []
        for prior, current, (after, report) in zip(self.before, self.active, exits):
            require(
                after.keys() == _STATE
                and all(after[k] == current[k] for k in adapter._COORDS)
                and after["sample_sha256"] == self.sample
                and after["quiescent"] is True
                and after["patch_sha256"] is None
                and after["state_sha256"] == prior["state_sha256"]
                and report.keys() == _EXIT | {"sample_sha256"}
                and report["sample_sha256"] == self.sample,
                "unconfirmed worker rollback",
            )
            ranks.append(dict(after_sha256=after["state_sha256"], **{k: report[k] for k in _EXIT}))
        return dict(
            sample_sha256=owner["sample_sha256"],
            activation_sha256=self.live["activation_sha256"],
            released=owner["released"],
            quiescent=owner["quiescent"],
            ranks=ranks,
        )
