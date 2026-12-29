"""Synthetic allocator traces and one local callback test. No accelerator calls."""

from copy import deepcopy
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_rewrite_allocation as allocation
    import switch_rewrite_host as host_graph
    from switch_rewrite_host_capture import Recorder


def make_wait(host, consumer_id, rank=0, *, sequence=0, live=90, requested=30, released=30):
    """Illustrative bytes and clocks only. Never use as an allocator adapter."""
    return dict(
        host_id=host["id"],
        rank=rank,
        requested_bytes=requested,
        blocked_ns=host["start_ns"],
        live_bytes=live,
        released_ns=host["end_ns"],
        released_bytes=released,
        retry_ns=host["end_ns"],
        retry_live_bytes=live - released,
        success=True,
        after_bytes=live - released + requested,
        reason="capacity",
        sequence=sequence,
        release_sequence=sequence + 1,
        retry_sequence=sequence + 2,
        consumer_id=consumer_id,
    )


def _span(key, thread, start, end, *deps, kind="sync"):
    return dict(id=key, kind=kind, thread=thread, start_ns=start, end_ns=end, deps=list(deps))


def example():
    group = dict(
        start_ns=90,
        requests=[dict(end_ns=180, tokens=1, visible_ns=[171])],
        execution=dict(
            group_index=0,
            ranks=[
                dict(rank=r, steps=[dict(start_ns=140, end_ns=170, slots=[[0, 1, 0, 1]])])
                for r in (0, 1)
            ],
        ),
    )
    devices = [
        dict(
            id=f"d{r}_9",
            rank=r,
            step=0,
            kind="compute",
            label="matmul",
            start_ns=145,
            end_ns=160,
            error_ns=1,
        )
        for r in (0, 1)
    ]
    record = dict(
        group_index=0,
        host=[
            _span("h1", 0, 95, 110),
            _span("h2", 0, 115, 137, "h1", kind="launch"),
            _span("h3", 1, 114, 132, kind="launch"),
        ],
        device_deps={"d0_9": ["h2"], "d1_9": ["h3"]},
        finishes=[["d0_9", "d1_9"]],
    )
    return group, devices, record, [make_wait(record["host"][0], "d0_9")]


def _verify(args, peak=None):
    return allocation.verify(
        *args, peak_bytes=[90, 90] if peak is None else peak, capacity_bytes=100
    )


class Allocation(unittest.TestCase):
    def test_peak_alone_cannot_prove_blocking(self):
        gib = 2**30
        h = dict(
            id="oom",
            kind="capacity",
            rank=0,
            start_ns=1000,
            end_ns=190000,
            deps=["f"],
            requested_bytes=30 * gib,
        )
        p, cap = [43 * gib, 40 * gib, 48 * gib, 47 * gib], 64 * gib
        # The old peak-only check calls this a 94.5% capacity stall even if
        # 34 GiB were live and the whole 30 GiB request already fit.
        self.assertGreater(h["requested_bytes"], cap - p[0])
        self.assertEqual((h["end_ns"] - h["start_ns"]) / 200000, 0.945)
        for live in (20, 34):
            w = make_wait(h, "compute", live=live * gib, released=live * gib, requested=30 * gib)
            with self.assertRaisesRegex(ValueError, "shortfall"):
                allocation.verify_wait(w, h, p, cap)
        w = make_wait(h, "compute", live=35 * gib, released=30 * gib, requested=30 * gib)
        self.assertEqual(allocation.verify_wait(w, h, p, cap)["shortfall_bytes"], gib)
        for bad in (dict(h, requested_bytes=True), dict(h, rank=1), dict(h, kind="queue")):
            with self.assertRaises(ValueError):
                allocation.verify_wait(w, bad, p, cap)

    def test_verified_summary_and_empty_waits_do_not_change_sync(self):
        args = example()
        original = deepcopy(args)
        self.assertEqual(
            _verify(args),
            [
                dict(
                    host_id="h1",
                    rank=0,
                    requested_bytes=30,
                    shortfall_bytes=20,
                    wait_ns=15,
                    sequence=0,
                    retry_sequence=2,
                    consumer_id="d0_9",
                )
            ],
        )
        self.assertEqual(_verify((*args[:3], [])), [])
        self.assertEqual(args, original)
        for peak in ([89, 90], [90], [90, 101], [90, False]):
            with self.assertRaises(ValueError):
                _verify(args, peak)

    def test_accounting_timestamps_and_explicit_outcome(self):
        group, devices, record, waits = example()
        w = waits[0]
        for changes in (
            dict(reason="fragmentation"),
            dict(success=1),
            dict(success=False),
            dict(host_id="h2"),
            dict(host_id="h9"),
            dict(blocked_ns=96),
            dict(blocked_ns=89),
            dict(released_ns=109),
            dict(retry_ns=109),
            dict(retry_ns=145),
            dict(sequence=False),
            dict(retry_sequence=3),
            dict(release_sequence=2),
            dict(retry_live_bytes=61),
            dict(after_bytes=89),
            dict(requested_bytes=101),
            dict(live_bytes=-1),
            dict(released_bytes=91),
            dict(released_bytes=19, retry_live_bytes=71, after_bytes=101),
            dict(released_bytes=20, retry_live_bytes=70, after_bytes=100),
            dict(rank=True),
            dict(rank=2),
            dict(extra=1),
            dict(blocked_ns=95.0),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                _verify((group, devices, record, [dict(w, **changes)]))
        for key in w:
            with self.subTest(missing=key), self.assertRaises(ValueError):
                _verify((group, devices, record, [{k: v for k, v in w.items() if k != key}]))

    def test_rank_and_explicit_consumption_not_time_alone(self):
        group, devices, record, waits = example()
        for changes in (
            dict(consumer_id="d1_9"),
            dict(consumer_id="h2"),
            dict(consumer_id="d0_8"),
            dict(rank=1, consumer_id="d1_9"),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                _verify((group, devices, record, [dict(waits[0], **changes)]))
        # Both tasks have valid launches, both depend on h1, but only one has rank 0.
        record["host"][2]["deps"] = ["h1"]
        host_graph.build(group, devices, record)
        with self.assertRaises(ValueError):
            _verify((group, devices, record, [dict(waits[0], consumer_id="d1_9")]))
        waits[0].update(rank=1, consumer_id="d1_9")
        self.assertEqual(_verify((group, devices, record, waits))[0]["rank"], 1)

    def test_reused_observations_and_adjacent_ledger(self):
        group, devices, record, waits = example()
        with self.assertRaises(ValueError):
            _verify((group, devices, record, waits * 2))
        record["host"][1]["deps"] = ["h4"]
        event = _span("h4", 0, 110, 115, "h1")
        record["host"].append(event)
        first = waits[0]
        second = make_wait(event, "d0_9", sequence=3)
        for bad in (
            make_wait(event, "d0_9", sequence=2),
            make_wait(event, "d0_9", sequence=3, live=89),
            dict(second, blocked_ns=109),
        ):
            with self.assertRaises(ValueError):
                _verify((group, devices, record, [first, bad]))
        self.assertEqual(len(_verify((group, devices, record, [second, first]))), 2)

    def test_unconsumed_allocations_cannot_be_freed_twice(self):
        group, devices, record, _ = example()
        record["host"][1]["deps"] = ["h4"]
        second = _span("h4", 0, 110, 115, "h1")
        record["host"].append(second)
        waits = [
            make_wait(row, "d0_9", sequence=k, requested=90, released=90)
            for k, row in ((0, record["host"][0]), (3, second))
        ]
        for w, row in zip(waits, (record["host"][0], second)):
            self.assertEqual(allocation.verify_wait(w, row, [90, 90], 100)["shortfall_bytes"], 80)
        # Both 90 byte allocations must coexist until at least t=144. Neither
        # can explain the 90 bytes allegedly freed by the second transaction.
        with self.assertRaisesRegex(ValueError, "unconsumed"):
            _verify((group, devices, record, waits))
        waits[0]["consumer_id"] = "early"
        allocation.verify_transactions(waits, {"early": 115, "d0_9": 144})
        with self.assertRaisesRegex(ValueError, "unconsumed"):
            allocation.verify_transactions(waits, {"early": 116, "d0_9": 144})
        # A non-adjacent ledger still cannot omit an outstanding allocation.
        waits[1] = make_wait(second, "d0_9", sequence=7, live=89)
        with self.assertRaisesRegex(ValueError, "unconsumed"):
            allocation.verify_transactions(waits, {"early": 112, "d0_9": 144})

    def test_cpu_callback_binds_exported_handles_only(self):
        rec = Recorder(1, 1)
        blocked = dict(
            rank=0,
            requested_bytes=30,
            blocked_ns=time.perf_counter_ns(),
            live_bytes=90,
            reason="capacity",
            sequence=17,
        )

        def release_and_retry():
            return dict(
                rank=0,
                requested_bytes=30,
                released_ns=time.perf_counter_ns(),
                released_bytes=30,
                retry_ns=time.perf_counter_ns(),
                retry_live_bytes=60,
                success=True,
                after_bytes=90,
                release_sequence=18,
                retry_sequence=19,
            )

        handle, bind = allocation.capture(rec, blocked, lambda: sum(range(50)), release_and_retry)
        with rec.span("launch", deps=[handle]) as launch:
            sum(range(25))
        consumer = rec.device(87, deps=[launch])
        with self.assertRaises(ValueError):
            bind(consumer)
        rec.finish(0, deps=[consumer])
        record = rec.export({87: (0, 42)})
        h = record["host"][0]
        w = bind(consumer)
        self.assertEqual(w["host_id"], h["id"])
        self.assertEqual(w["consumer_id"], "d0_42")
        self.assertEqual(allocation.verify_wait(w, h, [90], 100)["sequence"], 17)
        with self.assertRaises(ValueError):
            bind(launch)

    def test_failed_release_propagates(self):
        def fail():
            raise RuntimeError("no release")

        blocked = dict(
            rank=0,
            requested_bytes=30,
            blocked_ns=time.perf_counter_ns(),
            live_bytes=90,
            reason="capacity",
            sequence=17,
        )
        with self.assertRaisesRegex(RuntimeError, "no release"):
            allocation.capture(Recorder(0, 1), blocked, fail, lambda: self.fail())

    def test_collection_rejects_mismatched_retry_or_post_release_wakeup(self):
        for change in (
            dict(rank=1),
            dict(requested_bytes=29, after_bytes=89),
            dict(success=False),
            dict(released_ns=95),
            dict(retry_ns=140),
        ):
            blocked = dict(
                rank=0,
                requested_bytes=30,
                blocked_ns=90,
                live_bytes=90,
                reason="capacity",
                sequence=0,
            )
            retry = dict(
                rank=0,
                requested_bytes=30,
                released_ns=120,
                released_bytes=30,
                retry_ns=126,
                retry_live_bytes=60,
                success=True,
                after_bytes=90,
                release_sequence=1,
                retry_sequence=2,
            )
            with (
                self.subTest(change=change),
                patch.object(time, "perf_counter_ns", side_effect=[93, 94, 110, 115, 130]),
                self.assertRaises(ValueError),
            ):
                allocation.capture(
                    Recorder(0, 1), blocked, lambda: None, lambda: dict(retry, **change)
                )

    def test_same_sequence_on_different_ranks_is_independent(self):
        group, devices, record, waits = example()
        second = _span("h4", 1, 95, 110)
        record["host"].append(second)
        record["host"][2]["deps"] = ["h4"]
        waits.append(make_wait(second, "d1_9", rank=1))
        self.assertEqual([x["rank"] for x in _verify((group, devices, record, waits))], [0, 1])


if __name__ == "__main__":
    unittest.main()
