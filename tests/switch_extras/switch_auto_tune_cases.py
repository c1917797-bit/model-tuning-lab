"""Deterministic CPU optimizer counterexamples, no model files or performance claims."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_auto_tune as tune
    from switch_trial import digest


def sample(latency, optimized=False, answer="answers"):
    head = latency // 4 if optimized else 3 * latency // 4
    return dict(
        latency_ns=latency,
        profile_ns=dict(lm_head=head, attention=latency - head),
        answers_sha256=digest(answer),
    )


class Tuning(unittest.TestCase):
    def setUp(self):
        self.measurements = []
        self.scale = 100

    def measure(self, cfg):
        self.measurements.append(cfg.copy())
        scale = self.scale
        if cfg["optimized"]:
            scale = scale * 3 // 4
        if cfg["threads"] < 4:
            scale *= 2
        return sample(scale, cfg["optimized"])

    def test_native_first_warmup_and_paired_budget(self):
        calls = []

        def measure(cfg):
            calls.append(cfg)
            if len(calls) <= 2:
                return sample(1 if not cfg["optimized"] else 10000)
            return sample(100 if not cfg["optimized"] else 75, cfg["optimized"])

        result = tune.optimize(measure, max_threads=1)
        self.assertEqual(
            [x["optimized"] for x in calls], [False, True, True, False, False, True, True, False]
        )
        self.assertEqual(result["action"], "cpu_candidate_only")
        self.assertEqual(result["trials"][0]["gain"], 0.25)
        self.assertTrue(result["trials"][0]["profiles"]["shifted"])
        self.assertTrue(result["performance_pass"])
        self.assertFalse(result["deployment_permitted"] or result["service_evidence"])
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))

    def test_replan_from_measurements_and_withhold_regressions(self):
        key = digest("batch")
        a = tune.optimize(self.measure, max_threads=4, context_sha256=key)
        self.assertEqual(len(self.measurements), 24)
        self.assertEqual(a["selected"], dict(threads=4, optimized=True))
        self.assertEqual(len(a["rankings"]), 2)
        self.assertTrue(any(r["two"] > r["one"] for r in a["rankings"][0]))
        self.assertTrue(all(r["two"] == r["one"] for r in a["rankings"][1]))
        self.assertEqual(
            [x["config"] for x in a["trials"][1:]],
            [scores[0]["config"] for scores in a["rankings"]],
        )
        self.scale = 108
        previous = [a["history_entry"]] * 2
        b = tune.optimize(self.measure, max_threads=4, context_sha256=key, history=previous)
        self.assertEqual(b["prior_observations"], 3)
        fit = b["trials"][0]["calibration"]
        self.assertEqual(fit["history_runs"], 1)
        self.assertGreater(fit["prior"], 0)
        denied = [t["config"] for t in a["trials"] if t["gain"] <= 0]
        self.assertTrue(denied)
        self.assertFalse(any(t["config"] in denied for t in b["trials"]))

    def test_short_budget_never_awards_a_pass_or_supplies_a_gain(self):
        a = tune.optimize(self.measure, max_threads=4, short=True)
        self.assertEqual(len(self.measurements), 4)
        self.assertEqual(a["action"], "short_budget")
        self.assertFalse(a["selected"]["optimized"] or a["performance_pass"])
        b = tune.optimize(self.measure, max_threads=4, history=[a["history_entry"]])
        self.assertEqual(b["prior_observations"], 0)
        self.assertEqual(b["trials"][0]["calibration"]["history_runs"], 0)

    def test_any_answer_mismatch_vetoes_and_blocks_repeated_forward(self):
        for at in (2, 4, 9):
            count = 0

            def wrong(cfg):
                nonlocal count
                count += 1
                return sample(100, answer="first" if count < at else "different")

            with self.subTest(at=at):
                a = tune.optimize(wrong, max_threads=4)
                self.assertEqual(a["action"], "answer_mismatch")
                self.assertFalse(a["performance_pass"])
                self.assertEqual(count, at + at % 2)
                b = tune.optimize(
                    lambda _: self.fail("unexpected new timing"),
                    max_threads=4,
                    history=[a["history_entry"]],
                )
                self.assertEqual(b["action"], "review_previous_failure")
                self.assertFalse(b["performance_pass"])
                self.assertIsNone(b["history_entry"])

    def test_powerless_or_unstable_improvement_and_prior_loss(self):
        for wait in ((100, 100, 100), (99, 99, 99), (50, 110, 50)):
            times = iter([90, *wait])
            result = tune.optimize(
                lambda c: sample(next(times) if c["optimized"] else 100), max_threads=1
            )
            self.assertEqual(result["action"], "retain_native")
        prev = tune.optimize(lambda c: sample(135 if c["optimized"] else 100), max_threads=1)
        now = tune.optimize(self.measure, max_threads=1, history=[prev["history_entry"]])
        self.assertLess(now["trials"][0]["calibration"]["prior"], 0)
        self.assertEqual(now["action"], "retain_native")

    def test_no_changed_input_or_history_clock(self):
        key = digest("context")
        a = tune.optimize(self.measure, max_threads=1, context_sha256=key)
        entry = a["history_entry"]
        tampered = deepcopy(entry)
        tampered["trials"][0]["rounds"][1]["native"]["latency_ns"] += 1
        for row, threads, context in [
            (entry, 2, key),
            (entry, 1, digest("other")),
            (tampered, 1, key),
        ]:
            with self.assertRaises(ValueError):
                tune.optimize(
                    lambda _: self.fail("new call"),
                    max_threads=threads,
                    history=[row],
                    context_sha256=context,
                )
        for bad in [
            dict(latency_ns=0),
            dict(latency_ns=True),
            dict(answers_sha256="x"),
            dict(profile_ns={"cpu": 101}),
            dict(profile_ns={"cpu": -1}),
        ]:
            with self.assertRaises(ValueError):
                tune.optimize(lambda _: dict(sample(100), **bad), max_threads=1)

    def test_large_adaptive_thread_floor_and_legacy_history(self):
        key = digest("input")
        for limit in (3, 4, 8, 33, 48, 128):
            with self.subTest(limit=limit):
                self.measurements.clear()
                run = tune.optimize(self.measure, max_threads=limit, context_sha256=key, large=True)
                self.assertEqual(len(self.measurements), 24)
                self.assertEqual(len(run["rankings"]), 2)
                self.assertTrue(
                    all(
                        max(2, (limit + 1) // 2) <= m["threads"] <= limit for m in self.measurements
                    )
                )
                allowed = {n for n in ((limit + 1) // 2, (3 * limit + 3) // 4) if n < limit}
                self.assertEqual(
                    {
                        (s["config"]["threads"], s["config"]["optimized"])
                        for s in run["rankings"][0]
                    },
                    {(n, b) for n in allowed for b in (True, False)},
                )
                self.assertTrue(run["history_entry"]["large"])
                with self.assertRaises(ValueError):
                    tune.optimize(
                        None, max_threads=limit, context_sha256=key, history=[run["history_entry"]]
                    )
        for limit in (1, 2):
            with self.assertRaises(ValueError):
                tune.optimize(None, max_threads=limit, large=True)
        old = tune.optimize(self.measure, max_threads=4, context_sha256=key)
        self.assertNotIn("large", old["history_entry"])
        self.assertEqual({c["config"]["threads"] for c in old["rankings"][0]}, {1, 2})
        with self.assertRaises(ValueError):
            tune.optimize(
                None, max_threads=4, context_sha256=key, large=True, history=[old["history_entry"]]
            )

    def test_each_forward_is_durable_and_interrupted_search_resumes_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run" / "forwards.json"
            args = dict(max_threads=48, large=True, context_sha256=digest("job"))
            expected = tune.optimize(self.measure, **args)
            calls = self.measurements[:]
            self.measurements.clear()

            def partial(cfg):
                if len(self.measurements) == 13:
                    raise RuntimeError("interrupted")
                return self.measure(cfg)

            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                tune.optimize(partial, journal=path, **args)
            snapshot = path.read_bytes()
            rows = json.loads(snapshot)["body"]["rows"]
            self.assertEqual([x["request"]["config"] for x in rows], calls[:13])
            self.assertEqual([x["request"]["index"] for x in rows], list(range(13)))
            self.assertEqual(
                [i for i, x in enumerate(rows) if x["request"]["warmup"]], [0, 1, 8, 9]
            )
            for drift in (
                dict(replay=True),
                dict(context_sha256=digest("other")),
                dict(large=False),
                dict(short=True),
                dict(max_threads=24),
                dict(history=[expected["history_entry"]]),
            ):
                with self.assertRaises(ValueError):
                    tune.optimize(
                        lambda _: self.fail("measured"), journal=path, **dict(args, **drift)
                    )
            self.assertEqual(path.read_bytes(), snapshot)
            actual = tune.optimize(self.measure, journal=path, **args)
            self.assertEqual(self.measurements, calls)
            self.assertEqual(actual, expected)
            sealed = path.read_bytes()
            self.assertEqual(tune.optimize(None, replay=True, journal=path, **args), expected)
            self.assertEqual(tune.optimize(None, journal=path, **args), expected)
            self.assertEqual(path.read_bytes(), sealed)

    def test_tampering_with_journal_measurement_selection_or_final_seal_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "local.json"
            args = dict(max_threads=8, large=True, context_sha256=digest("job"), journal=path)
            tune.optimize(self.measure, **args)
            saved = json.loads(path.read_bytes())
            for fault in ("time", "order", "extra", "missing", "seal"):
                doc = deepcopy(saved)
                rows = doc["body"]["rows"]
                if fault == "time":
                    rows[0]["measurement"]["latency_ns"] += 1
                elif fault == "order":
                    rows[11]["request"]["config"]["threads"] = 1
                elif fault == "extra":
                    rows.append(rows[0])
                elif fault == "missing":
                    rows.pop()
                else:
                    doc["body"]["result_sha256"] = digest("different")
                if fault != "time":
                    doc["sha256"] = digest(doc["body"])
                path.write_text(json.dumps(doc))
                with self.subTest(fault=fault), self.assertRaises(ValueError):
                    tune.optimize(None, replay=True, **args)

    def test_short_and_answer_failure_are_replayable_but_not_approved(self):
        with tempfile.TemporaryDirectory() as tmp:
            for short in (True, False):
                path = Path(tmp) / ("short" if short else "wrong")
                args = dict(
                    max_threads=8,
                    large=True,
                    context_sha256=digest("job"),
                    journal=path,
                    short=short,
                )

                def check(cfg):
                    return sample(
                        100, answer="native" if short or not cfg["optimized"] else "different"
                    )

                result = tune.optimize(check, **args)
                self.assertEqual(result["action"], "short_budget" if short else "answer_mismatch")
                self.assertEqual(result["forward_calls"], 4 if short else 2)
                self.assertFalse(result["performance_pass"] or result["deployment_permitted"])
                self.assertEqual(tune.optimize(None, replay=True, **args), result)
