"""S44 private GateUp prefetch on the original TP4 projection chain.

Only Z issues npu_prefetch, exactly once per real three-piece chain. Its
private stream is allocated at bind time. Leasing, both event edges, the
actual request and returning the stream to its slot all occur in compute.
The normal depth-two burst wall/device clocks and peak therefore include
these costs. No cache-hit inference, attention, BA, or service credit.
"""
import argparse
import inspect
import json
import os
from pathlib import Path

import joint41 as joint
from chain32 import check, instantiate, m, sha


HOME = Path(__file__).resolve().parent
JOINT = "abe0c54f3ed3b909afa8006d5fd3e8ea325d0d9bcbc241e2ff866aabe7856249"
MODE = "pf"
OP = "torch_npu.npu_prefetch"
STREAM_KEYS = ("main", "communication", "prefetch")


def source(ctrl, mode):
    check(mode == MODE, "wrong prefetch arm")
    start = ('        for i, select in enumerate(selectors):\n'
             '            x = t.index_select(d["x"], 0, select)')
    body = m.edit(ctrl, start,
                  '        lane = d["pf44"]\n        lane.issue(d["wup"])\n' + start)
    gate = '            mark(f"mlp.{i}.start")\n            up = linear(h["value"], d["wup"])'
    return m.edit(body, gate, '            if i == 0:\n                lane.acquire()\n' + gate)


def stream_ids(main, comm, private):
    streams = main, comm, private
    for field in ("npu_stream", "stream_id"):
        if all(hasattr(s, field) for s in streams):
            ids = [int(getattr(s, field)) for s in streams]
            check(len(set(ids)) == 3 and min(ids) >= 0, "prefetch stream alias")
            return field, dict(zip(STREAM_KEYS, ids))
    raise RuntimeError("no NPU stream identifier")


class Lane:
    """One private, reusable stream per binding. No cached outputs."""
    def __init__(self, t, npu, wup, comm):
        check(callable(getattr(npu, "npu_prefetch", None)), "npu_prefetch missing")
        self.device = t.npu
        self.request = npu.npu_prefetch
        self.weight = wup
        self.main = t.npu.current_stream()
        self.slot = t.npu.Stream()
        self.pending = None
        self.kind, self.ids = stream_ids(self.main, comm, self.slot)
        check(t.npu.current_stream() == self.main and self.slot != self.main
              and self.slot != comm, "invalid private stream")
        check(wup.dtype == t.bfloat16 and int(npu.get_npu_format(wup)) == 29
              and tuple(wup.shape) == m.g.DIMS["gate_up"], "nonresident GateUp")
        self.issued = self.waited = self.recycled = self.requested = 0

    def issue(self, wup):
        dev = self.device
        check(self.slot is not None and self.pending is None and wup is self.weight
              and dev.current_stream() == self.main, "prefetch lease or weight")
        private, self.slot = self.slot, None
        # The next burst or chain must not start fetching during an earlier
        # GateUp. No host synchronization or pre-issuance outside the burst.
        ready = dev.Event()
        ready.record()
        with dev.stream(private):
            check(dev.current_stream() == private, "wrong prefetch queue")
            private.wait_event(ready)
            size = wup.numel() * wup.element_size()
            self.request(wup, None, size)
            self.issued += 1
            self.requested += size
            done = dev.Event()
            done.record()
        self.pending = private, ready, done

    def acquire(self):
        check(self.pending is not None and self.slot is None
              and self.device.current_stream() == self.main, "prefetch wait order")
        private, ready, done = self.pending
        self.main.wait_event(done)
        self.waited += 1
        # Returning the lease after enqueueing the wait is safe. Every new
        # request first waits for a new main-stream event on this same device.
        self.pending = None
        self.slot = private
        self.recycled += 1

    def close(self):
        # The original trace/burst already synchronized on the successful
        # path. Also drain any partially enqueued private work on exceptions.
        self.device.synchronize()
        drained = self.pending is None and self.slot is not None
        self.slot = self.pending = self.weight = None
        return dict(pid=os.getpid(), stream_field=self.kind, streams=self.ids,
                    issued=self.issued, waited=self.waited, recycled=self.recycled,
                    requested_bytes=self.requested, drained=drained, operator=OP,
                    dependency=None)


def instrument(parent):
    def kernels(cfg, geom, step, rank, receipt):
        pre, measure = parent(cfg, geom, step, rank, receipt)
        original = pre.__globals__["bind"]
        check(original is measure.__globals__["bind"], "different preflight and timing bind")
        lane = None

        def bind(t, dist, d, stream, norm):
            nonlocal lane
            import torch_npu as npu
            result = original(t, dist, d, stream, norm)
            states = result[3]
            c, z = (states[a][0] for a in ("C", "Z"))
            check(c is not z and c["wup"] is z["wup"] and "pf44" not in c
                  and "pf44" not in z and lane is None, "GateUp sharing")
            lane = Lane(t, npu, z["wup"], stream)
            z["pf44"] = lane
            return result

        def wrap(fn, calls):
            execute = instantiate(fn, bind=bind)
            def run(*args):
                try:
                    row = execute(*args)
                finally:
                    if lane is not None:
                        receipt["prefetch44"] = lane.close()
                if row.get("complete"):
                    verify(receipt["prefetch44"], calls)
                return row
            return run

        return wrap(pre, 1), wrap(measure, (m.N + 1) * m.BURST)
    return kernels


def verify(record, calls):
    check(type(record.get("pid")) is int and record["pid"] > 0
          and record.get("operator") == OP and record["dependency"] is None
          and record.get("drained") is True, "prefetch attribution")
    streams = record["streams"]
    check(record["stream_field"] in ("npu_stream", "stream_id")
          and set(streams) == set(STREAM_KEYS)
          and all(type(v) is int and v >= 0 for v in streams.values())
          and len(set(streams.values())) == 3, "prefetch stream evidence")
    h, k = m.g.DIMS["gate_up"]
    check(all(type(record.get(key)) is int and record[key] == calls
              for key in ("issued", "waited", "recycled"))
          and type(record.get("requested_bytes")) is int
          and record["requested_bytes"] == calls * h * k * 2, "prefetch coverage")


def review_with(parent):
    def review(out, cfg):
        doc = parent(out, cfg)
        ranks = {}
        counts = dict(calls=0, requested_bytes=0, measured_calls=0)
        check(len(doc["active_layouts"]) == 32, "prefetch rank coverage")
        for i, entry in enumerate(doc["active_layouts"]):
            rank, frame = divmod(i, 8)
            check(entry["rank"] == rank and entry["physical"] == rank + 2, "prefetch placement")
            record = entry["prefetch44"]
            verify(record, 1 if frame < 4 else (m.N + 1) * m.BURST)
            check(ranks.setdefault(rank, record["pid"]) == record["pid"], "prefetch owner drift")
            counts["calls"] += record["issued"]
            counts["requested_bytes"] += record["requested_bytes"]
            if frame >= 4:
                counts["measured_calls"] += record["issued"] - (m.WARM + 1) * m.BURST
        check(len(set(ranks.values())) == 4 and counts["calls"] == 1456
              and counts["measured_calls"] == 1152, "prefetch rank or sample count")
        doc.update(prefetch44=dict(counts, pids=ranks, cache_hits_measured=False),
                   no_service_credit=True, candidate=MODE, screening_passed=doc["passed_frames"] == 4)
        return doc
    return review


def engine():
    """Private S41 engine using its unmerged control for both arms."""
    path = HOME / "joint41.py"
    check(not path.is_symlink() and Path(joint.__file__).resolve() == path
          and sha(path) == JOINT, "wrong joint41")
    # Keep the original S38 selective policy, both shared allocations, pinned
    # source checks and scanner. No S41 tail fusion or changed launch heights.
    programs = instantiate(joint.programs, source=source)
    script = inspect.getsource(joint.engine)
    script = m.edit(script, '("joint41.py","joint41_owner.sh")',
                    '("joint41.py","prefetch44.py","prefetch44_owner.sh")')
    script = m.edit(script, 'stage="joint41"', 'stage="prefetch44",prefetch_operator=OP')
    scope = dict(vars(joint), MODES=(MODE,), programs=programs, OP=OP,
                 schedule=m.schedule, tracer=lambda: m.trace)
    exec(compile(script, "<prefetch44.engine>", "exec"), scope)
    lib = scope["engine"](MODE)
    lib.kernels = instrument(lib.kernels)
    lib.review = review_with(lib.review)
    return lib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("results", type=Path, nargs="?")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--screen", type=Path)
    parser.add_argument("--pin")
    args = parser.parse_args()
    lib = engine()
    params = ("goz", MODE, args.screen)
    if args.out:
        check(args.pin and not args.results, "run needs frozen plan")
        lib.run(args.candidate, args.out, args.pin, *params)
        return
    check(bool(args.results) == bool(args.pin), "audit requires frozen plan")
    doc = (lib.audit(args.candidate, args.results, args.pin, *params) if args.results
           else lib.plan(args.candidate, *params)[0])
    print(json.dumps(doc, sort_keys=True, allow_nan=False))
    if args.results and not doc["screening_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
