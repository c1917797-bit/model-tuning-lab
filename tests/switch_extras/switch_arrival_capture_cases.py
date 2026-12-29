"""Arrival-ordered transport regressions using in-process callbacks only."""

from pathlib import Path
import sys
import threading
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    from switch_arrival_capture import capture
    from switch_trial import digest
finally:
    sys.path.pop(0)


class ArrivalCaptureCases(unittest.TestCase):
    def setUp(self):
        self.sid = digest("local arm")
        self.cfg = dict(concurrency=1, prefix_cache=1)
        self.calls = []
        self.arrivals([[0, 6], [0.25, 4.1]])

    def arrivals(self, times):
        loads = [dict(batch=1, input_tokens=8 + i, output_tokens=3) for i in range(len(times))]
        self.case = dict(
            workloads=loads,
            traffic=[
                dict(
                    workload_sha256=digest(w),
                    concurrency=len(seq),
                    cache_hit_rate=0.5,
                    arrivals_ms=seq,
                )
                for w, seq in zip(loads, times)
            ],
        )
        self.refs = [
            [
                dict(id=j, prompt_sha256=digest([i, j]), answer_sha256=digest([j, j + 1, j + 2]))
                for j in range(len(seq))
            ]
            for i, seq in enumerate(times)
        ]

    def run_capture(self, callback, timeout=3):
        return capture(self.case, self.cfg, self.sid, self.refs, callback, timeout)

    def valid(self, i, key, sid, deadline, stop):
        self.calls.append((i, key, sid, deadline, stop))
        for token in range(key, key + 3):
            yield dict(token_id=token)
        width = self.case["workloads"][i]["input_tokens"]
        yield dict(
            id=key,
            sample_id=sid,
            input_tokens=width,
            finish="stop",
            prompt_sha256=self.refs[i][key]["prompt_sha256"],
            cached_tokens=width if self.cfg["prefix_cache"] else 0,
        )

    def test_limit_is_actual_workers_and_precedes_callbacks(self):
        self.cfg["concurrency"] = 10000
        self.arrivals([[0] * 64, [0] * 65])
        with self.assertRaises(ValueError):
            self.run_capture(self.valid)
        self.assertEqual(self.calls, [])
        self.arrivals([[0]])
        self.assertEqual(self.run_capture(self.valid)[0][0]["tokens"], 3)
        self.assertEqual(len(self.calls), 1)

    def test_malformed_stream_closes_and_stops_queue(self):
        for fault in (
            "missing_cache",
            "overflow",
            "negative",
            "bool",
            "float",
            "disabled",
            "foreign",
            "wrong_prompt",
            "input",
            "finish",
            "after",
            "short",
            "overrun",
            "token",
            "quality",
            "missing_end",
            "wrong_id",
            "double_end",
        ):
            with self.subTest(fault=fault):
                closed = []
                self.cfg["prefix_cache"] = int(fault != "disabled")
                self.calls.clear()

                def bad(*args):
                    try:
                        data = list(self.valid(*args))
                        end = data[-1]
                        end["cached_tokens"] = {
                            "overflow": 9,
                            "negative": -1,
                            "bool": True,
                            "float": 1.0,
                            "disabled": 1,
                        }.get(fault, 0)
                        if fault == "missing_cache":
                            del end["cached_tokens"]
                        elif fault == "foreign":
                            end["sample_id"] = digest("other")
                        elif fault == "wrong_prompt":
                            end["prompt_sha256"] = digest("wrong prompt")
                        elif fault == "input":
                            end["input_tokens"] += 1
                        elif fault == "finish":
                            end["finish"] = "error"
                        elif fault == "after":
                            data.append(dict(token_id=0))
                        elif fault == "short":
                            data = [data[0], end]
                        elif fault == "overrun":
                            data.insert(0, dict(token_id=0))
                        elif fault == "token":
                            data[0] = dict(token_id=False)
                        elif fault == "quality":
                            data[0] = dict(token_id=77)
                        elif fault == "missing_end":
                            data.pop()
                        elif fault == "wrong_id":
                            end["id"] = False
                        elif fault == "double_end":
                            data.append(end)
                        yield from data
                    finally:
                        closed.append(True)

                with self.assertRaises(ValueError):
                    self.run_capture(bad)
                self.assertEqual(closed, [True])
                self.assertEqual(len(self.calls), 1)
                self.assertTrue(self.calls[0][-1].is_set())

    def test_failed_or_expired_peer_cancels_and_joins(self):
        self.cfg["concurrency"] = 2
        self.arrivals([[0, 0, 5000]])
        for fail in (True, False):
            with self.subTest(fail=fail):
                barrier = threading.Barrier(2, timeout=1)
                closed = []

                def peers(i, key, sid, deadline, stop):
                    try:
                        barrier.wait()
                        if fail and key == 1:
                            raise RuntimeError("private transport error")
                        stop.wait(2)
                        yield dict(token_id=key)
                    finally:
                        closed.append((key, stop.is_set()))

                start = time.monotonic()
                with self.assertRaises(ValueError):
                    self.run_capture(peers, timeout=1 if fail else 0.1)
                self.assertLess(time.monotonic() - start, 1.9)
                self.assertEqual(sorted(x[0] for x in closed), [0, 1])
                self.assertIn((0, True), closed)

    def test_shared_schedule_and_late_dispatch_counts_as_latency(self):
        def slow(*args):
            if args[:2] == (0, 0):
                time.sleep(0.02)
            yield from self.valid(*args)

        result = self.run_capture(slow)
        self.assertEqual([(i, j) for i, j, *_ in self.calls], [(0, 0), (1, 0), (1, 1), (0, 1)])
        self.assertEqual({row[2] for row in self.calls}, {self.sid})
        self.assertEqual(len({row[3] for row in self.calls}), 1)
        self.assertEqual(len({id(row[4]) for row in self.calls}), 1)
        for i, rows in enumerate(result):
            self.assertEqual([x["id"] for x in rows], [0, 1])
            for j, row in enumerate(rows):
                arrival = self.case["traffic"][i]["arrivals_ms"][j]
                self.assertEqual(row["arrival_ms"], arrival)
                self.assertGreaterEqual(row["dispatch_ms"], arrival)
                self.assertLessEqual(row["dispatch_ms"], arrival + row["first_ms"])
                self.assertLess(row["first_ms"], row["last_ms"])
                self.assertLessEqual(row["last_ms"], row["end_ms"])
                self.assertEqual(row["cached_tokens"], row["input_tokens"])
                self.assertEqual(row["answer_sha256"], self.refs[i][j]["answer_sha256"])
        self.assertGreaterEqual(result[1][0]["first_ms"], 15)

    def test_parallelism_shared_across_classes_and_future_release(self):
        self.arrivals([[0, 15, 20], [0, 12, 15]])
        self.cfg.update(concurrency=2, prefix_cache=0)
        gate = threading.Barrier(2, timeout=1)
        ids = set()

        def parallel(i, key, *args):
            ids.add(threading.get_ident())
            if key == 0:
                gate.wait()
            yield from self.valid(i, key, *args)

        result = self.run_capture(parallel)
        self.assertEqual(len(ids), 2)
        ordered = sorted(
            (r["arrival_ms"], i, r["id"], r["dispatch_ms"])
            for i, rows in enumerate(result)
            for r in rows
        )
        self.assertEqual([r[3] for r in ordered], sorted(r[3] for r in ordered))
        self.assertTrue(all(arrival <= sent for arrival, _, _, sent in ordered))
        self.assertTrue(all(r["cached_tokens"] == 0 for rows in result for r in rows))


if __name__ == "__main__":
    unittest.main()
