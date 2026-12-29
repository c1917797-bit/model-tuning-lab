"""Private, per-group host instrumentation for the separate profiling pass."""

from contextlib import contextmanager
import re
import threading
import time

from switch_trial import require


_KINDS = ("queue", "launch", "compile", "sync", "schedule")


def _index(value):
    return type(value) is int and 0 <= value < 2**63


def _correlation(key):
    # A runtime can scope numeric IDs by rank, stream and task instance.
    def numeric(n):
        return type(n) is int and 0 <= n < 2**64

    return (
        numeric(key)
        or (type(key) is tuple and 1 <= len(key) <= 8 and all(map(numeric, key)))
        or (type(key) is str and re.fullmatch(r"[a-zA-Z0-9_.:-]{1,128}", key))
    )


class Recorder:
    """One local process, one profiling group, explicit dependencies only.

    The opaque handles are local to this instance. Never infer an edge from a
    timestamp or thread. The verified replay graph checks actual device clocks.
    """

    def __init__(self, group_index, slots):
        require(_index(group_index) and _index(slots) and slots, "invalid group or slot count")
        self._group = group_index
        self._slots = slots
        self._lock = threading.Lock()
        self._threads = {}
        self._running = {}
        self._host = []
        self._devices = {}
        self._ids = {}
        self._finishes = {}
        self._sealed = self._failed = False

    def _check(self):
        require(not self._failed and not self._sealed, "failed or exported group")

    def _dependencies(self, deps):
        require(type(deps) in (tuple, list), "provide explicit ordered dependency handles")
        refs = tuple(deps)
        require(
            all(type(h) is object and h in self._ids for h in refs) and len(set(refs)) == len(refs),
            "foreign, unfinished or duplicate dependency",
        )
        return refs

    @contextmanager
    def span(self, kind, *, deps=()):
        """Measure wall time in the actual worker. No lock is held during the callback."""
        thread = threading.current_thread()
        with self._lock:
            self._check()
            require(type(kind) is str and kind in _KINDS, "unsupported host kind")
            require(thread not in self._running, "overlapping spans on a single thread")
            require(len(self._finishes) < self._slots, "all requests already finished")
            refs = self._dependencies(deps)
            number = self._threads.setdefault(thread, len(self._threads))
            handle = object()
            name = "h" + str(len(self._host) + 1)
            row = dict(id=name, kind=kind, thread=number, deps=refs)
            self._host.append(row)
            self._running[thread] = handle
            start = time.perf_counter_ns()
        try:
            yield handle
            end = time.perf_counter_ns()
            with self._lock:
                require(threading.current_thread() is thread, "host span changed thread")
                require(_index(start) and _index(end) and start < end, "invalid host clock")
                row.update(start_ns=start, end_ns=end)
                del self._running[thread]
                self._ids[handle] = name
        except BaseException:
            # Even a caller that suppresses a worker error must not publish
            # the rest of the group as if every span had completed.
            with self._lock:
                self._failed = True
            raise

    def assert_launch(self, handle):
        """Only instrument the actual worker while its launch interval is open."""
        with self._lock:
            self._check()
            thread = threading.current_thread()
            require(
                type(handle) is object and self._running.get(thread) is handle,
                "expected an active launch on this thread",
            )
            worker = self._threads[thread]
            row = next(r for r in reversed(self._host) if r["thread"] == worker)
            require(row["kind"] == "launch", "not a launch interval")

    def exported_id(self, handle):
        """Resolve this group's opaque handle only after the correlation map was sealed."""
        with self._lock:
            require(
                self._sealed and type(handle) is object and handle in self._ids,
                "need a sealed local event handle",
            )
            return self._ids[handle]

    def device(self, correlation_id, *, deps):
        """Declare a runtime correlation, never synthesize device times or a launch edge."""
        with self._lock:
            self._check()
            require(len(self._finishes) < self._slots, "all requests already finished")
            require(
                _correlation(correlation_id) and correlation_id not in self._devices,
                "invalid or duplicate device correlation",
            )
            refs = self._dependencies(deps)
            require(refs, "device needs an explicit launch path")
            handle = object()
            self._devices[correlation_id] = handle, refs
            self._ids[handle] = None  # resolved only after the actual export
            return handle

    def finish(self, slot, *, deps):
        """Bind an actual completion to its slot. The stream collector owns end_ns."""
        with self._lock:
            self._check()
            require(
                _index(slot) and slot < self._slots and slot not in self._finishes,
                "invalid or already finished slot",
            )
            refs = self._dependencies(deps)
            require(refs, "request needs an explicit completion dependency")
            self._finishes[slot] = refs

    def export(self, mapping):
        """Seal and detach a record using independently checked correlation -> (rank, index).

        Index is zero-based in the rank's sorted activation timeline, not a
        physical CSV line number or an ordinal local to a group or a step.
        """
        with self._lock:
            self._check()
            require(
                not self._running and len(self._finishes) == self._slots,
                "unfinished host spans or request slots",
            )
            require(type(mapping) is dict, "explicit device correlation map required")
            bindings = mapping.copy()
            require(
                all(_correlation(k) for k in bindings) and bindings.keys() == self._devices.keys(),
                "missing or extra device correlation",
            )
            ids = self._ids.copy()
            assigned = set()
            for key, (handle, _) in self._devices.items():
                target = bindings[key]
                require(
                    type(target) in (tuple, list) and len(target) == 2,
                    "expected physical rank and timeline index",
                )
                rank, index = target
                require(
                    _index(rank) and _index(index) and (rank, index) not in assigned,
                    "invalid or reused physical device event",
                )
                assigned.add((rank, index))
                ids[handle] = f"d{rank}_{index}"

            def names(deps):
                return [ids[h] for h in deps]

            result = dict(
                group_index=self._group,
                host=[dict(row, deps=names(row["deps"])) for row in self._host],
                device_deps={ids[h]: names(deps) for h, deps in self._devices.values()},
                finishes=[names(self._finishes[i]) for i in range(self._slots)],
            )
            self._sealed = True
            self._ids = ids
            self._devices.clear()
            self._threads.clear()
            return result
