"""Local Python callback tests. No profiler, model, accelerator or timing threshold."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_rewrite_capture as stream
    import switch_rewrite_host as host
    from switch_rewrite_host_capture import Recorder
    from switch_trial import digest
finally:
    sys.path.pop(0)


class HostCapture(unittest.TestCase):
    def test_synthetic_schema_only_with_graph_validator(self):
        # Isolated integer fixture for the graph contract. Do not mix with the
        # real CPU clock tests or create an activation, profile or receipt.
        rec = Recorder(8, 1)
        with patch.object(time, "perf_counter_ns", side_effect=[100, 105, 121, 130]):
            with rec.span("launch") as dispatch:
                pass
            linked = rec.device(254, deps=[dispatch])
            with rec.span("sync", deps=[linked]) as done:
                pass
        rec.finish(0, deps=[done])
        record = rec.export({254: (0, 94)})
        step = dict(start_ns=108, end_ns=121, slots=[[0, 1, 0, 1]])
        group = dict(
            start_ns=90,
            requests=[dict(end_ns=150, tokens=1, visible_ns=[145])],
            execution=dict(group_index=8, ranks=[dict(rank=0, steps=[step])]),
        )
        event = dict(
            id="d0_94",
            rank=0,
            step=0,
            kind="unknown",
            label="fixture",
            start_ns=110,
            end_ns=120,
            error_ns=0,
        )
        nodes = host.build(group, [event], record)
        self.assertEqual([x["id"] for x in nodes], ["h1", "d0_94", "h2"])
        with self.assertRaises(ValueError):
            host.build(group, [dict(event, id="d0_0")], record)

    def test_in_memory_stream_uses_the_same_clock_and_keeps_inputs_out(self):
        # Pure Python work, no inference. Use only the local callback clock,
        # without creating a benchmark arm or a mock device measurement.
        rec = Recorder(0, 1)
        private = "synthetic callback input"
        pin = hashlib.sha256(private.encode()).hexdigest()

        def encode(data, parent):
            with rec.span("compile", deps=[parent]) as task:
                token = sum(data) % 17
            return token, task

        def generate(texts, options, deadline):
            with rec.span("schedule") as scheduled:
                data = texts[0].encode()
            with ThreadPoolExecutor(max_workers=1) as pool:
                value, task = pool.submit(encode, data, scheduled).result()
            yield dict(index=0, token_id=value)
            rec.finish(0, deps=[task])
            yield dict(
                index=0,
                input_tokens=len(data),
                prompt_sha256=pin,
                finish="stop",
                cached_tokens=0,
                empty=False,
            )

        key = digest("local-callback")
        group = stream._group(generate, (private,), [key], {key: pin}, {"max_tokens": 2}, 10**10)
        record = rec.export({})
        before, after = record["host"]
        row = group["requests"][0]
        self.assertNotEqual(before["thread"], after["thread"])
        self.assertLessEqual(group["start_ns"], before["start_ns"])
        self.assertLessEqual(before["end_ns"], after["start_ns"])
        self.assertLessEqual(after["end_ns"], row["first_ns"])
        self.assertLessEqual(row["first_ns"], row["end_ns"])
        self.assertEqual(record["finishes"], [["h2"]])
        for value in (private, pin, key, row["answer_sha256"]):
            self.assertNotIn(value, json.dumps(record))

    def test_wall_clock_and_real_overlapping_python_workers(self):
        rec = Recorder(group_index=2, slots=2)
        start = time.perf_counter_ns()
        with rec.span("schedule") as root:
            values = list(range(100))
        # Force two different worker threads to enter the test at the same time.
        # This barrier belongs only to the fixture, never to the recorder.
        gate = threading.Barrier(2, timeout=5)

        def work(slot):
            with rec.span("compile", deps=[root]) as child:
                gate.wait()
                result = sum((x + slot) ** 2 for x in values)
            rec.finish(slot, deps=[child])
            return result

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(list(pool.map(work, [0, 1])), [328350, 338350])
        end = time.perf_counter_ns()
        data = rec.export({})
        self.assertEqual(set(data), {"group_index", "host", "device_deps", "finishes"})
        self.assertEqual(data["group_index"], 2)
        self.assertEqual(data["device_deps"], {})
        self.assertEqual(json.loads(json.dumps(data)), data)
        self.assertEqual([r["id"] for r in data["host"]], ["h1", "h2", "h3"])
        parent, left, right = data["host"]
        self.assertEqual({r["thread"] for r in data["host"]}, {0, 1, 2})
        for row in data["host"]:
            self.assertEqual(set(row), {"id", "kind", "thread", "start_ns", "end_ns", "deps"})
            self.assertTrue(start <= row["start_ns"] < row["end_ns"] <= end)
        self.assertEqual(left["deps"], ["h1"])
        self.assertEqual(right["deps"], ["h1"])
        self.assertLessEqual(parent["end_ns"], min(left["start_ns"], right["start_ns"]))
        self.assertLess(
            max(left["start_ns"], right["start_ns"]), min(left["end_ns"], right["end_ns"])
        )
        self.assertCountEqual(data["finishes"], [["h2"], ["h3"]])

    def test_private_correlations_only_map_by_explicit_key(self):
        # Format test only. No device timestamps or device work are supplied.
        rec = Recorder(0, 2)
        with rec.span("queue") as entry:
            sum(range(80))
        pending = [entry]
        with rec.span("launch", deps=pending) as issued:
            pending.clear()
            sum(range(40))
        one = rec.device("corr-178", deps=[issued])
        two = rec.device((1, 7, 42), deps=[one])
        with rec.span("sync", deps=[two]) as ack:
            sum(range(120))
        rec.finish(1, deps=[ack])
        rec.finish(0, deps=[one, entry])
        out = rec.export({(1, 7, 42): (1, 3), "corr-178": (3, 154)})
        self.assertNotIn("corr-178", json.dumps(out))
        self.assertEqual(out["device_deps"], {"d3_154": ["h2"], "d1_3": ["d3_154"]})
        self.assertEqual([r["deps"] for r in out["host"]], [[], ["h1"], ["d1_3"]])
        self.assertEqual(out["finishes"], [["d3_154", "h1"], ["h3"]])
        with self.assertRaises(ValueError):
            rec.export({})
        with self.assertRaises(ValueError):
            with rec.span("launch"):
                pass

    def test_mapping_must_be_a_bijection_without_boolean_aliases(self):
        rec = Recorder(1, 1)
        with rec.span("launch") as start:
            sum(range(10))
        a = rec.device(1, deps=[start])
        b = rec.device(2, deps=[start])
        rec.finish(0, deps=[a, b])
        for bad in (
            {1: (0, 1)},
            {1: (0, 1), 2: (0, 1)},
            {True: (0, 1), 2: (0, 2)},
            {1: (0, 1), 2: (1, True)},
            {1: (0, 1), 2: (1, -1)},
            {1: (0, 1), 2: (1, 2), 3: (0, 3)},
            {1: (1, 1), 2: "d2_0"},
        ):
            with self.subTest(mapping=bad), self.assertRaises(ValueError):
                rec.export(bad)
        self.assertEqual(rec.export({1: (0, 1), 2: (1, 1)})["finishes"], [["d0_1", "d1_1"]])

    def test_no_inferred_edges_or_foreign_dependency_handles(self):
        rec = Recorder(0, 2)
        foreign = Recorder(1, 1)
        with foreign.span("queue") as other:
            sum(range(10))
        with rec.span("queue") as first:
            sum(range(10))
        with rec.span("schedule") as second:
            sum(range(10))
        for bad in ([other], ["h1"], [first, first], [], {second}):
            with self.assertRaises(ValueError):
                rec.finish(0, deps=bad)
        rec.finish(1, deps=[second])
        with self.assertRaises(ValueError):
            rec.finish(1, deps=[first])
        with self.assertRaises(ValueError):
            rec.export({})
        rec.finish(0, deps=[first])
        self.assertEqual([r["deps"] for r in rec.export({})["host"]], [[], []])

    def test_invalid_inputs_open_windows_and_duplicate_correlation(self):
        for args in ((True, 1), (0, 0), (0, 1.0), (-1, 2)):
            with self.assertRaises(ValueError):
                Recorder(*args)
        rec = Recorder(3, 1)
        with self.assertRaises(ValueError):
            with rec.span("unapproved label"):
                pass
        with rec.span("queue") as h:
            with self.assertRaises(ValueError):
                rec.export({})
            with self.assertRaises(ValueError):
                rec.finish(0, deps=[h])
            with self.assertRaises(ValueError):
                with rec.span("sync"):
                    pass
        for cid in (True, -1, 1.0, "", "sensitive path/label", (0, False)):
            with self.assertRaises(ValueError):
                rec.device(cid, deps=[h])
        with self.assertRaises(ValueError):
            rec.device(1, deps=[])
        d = rec.device(1, deps=[h])
        with self.assertRaises(ValueError):
            rec.device(1, deps=[d])
        for slot in (False, 1, -1):
            with self.assertRaises(ValueError):
                rec.finish(slot, deps=[d])

    def test_suppressed_callback_failures_and_zero_duration_cannot_export(self):
        rec = Recorder(0, 2)
        with rec.span("schedule") as root:
            sum(range(12))
        rec.finish(0, deps=[root])
        with self.assertRaisesRegex(RuntimeError, "worker"):
            with rec.span("compile"):
                raise RuntimeError("worker")
        with self.assertRaises(ValueError):
            rec.finish(1, deps=[root])
        with self.assertRaises(ValueError):
            rec.export({})
        broken = Recorder(0, 1)
        with patch.object(time, "perf_counter_ns", return_value=100), self.assertRaises(ValueError):
            with broken.span("compile"):
                pass
        with self.assertRaises(ValueError):
            broken.export({})


if __name__ == "__main__":
    unittest.main()
