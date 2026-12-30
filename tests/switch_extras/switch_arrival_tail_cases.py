"""Synthetic FIFO arrivals with unchanged answers, wall rates and completion clocks."""

import unittest
from copy import deepcopy
from random import Random

import switch_joint_cases as fixtures
from switch_joint_cases import digest, evidence, switch_space
import switch_arrival_tail as tail
from switch_arrival_steps_cases import example, steps
import switch_rewrite_metrics as fixed


class ArrivalTail(unittest.TestCase):
    def setUp(self):
        self.f = fixtures.Decisions()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)

    def replay(self, slow_rounds, *, waves=False, goal=3, ratio=1):
        f = self.f
        case = f.case
        arrivals = ([0, 24], [0, 8, 16])
        if waves:
            case["workloads"] = [dict(case["workloads"][0], batch=16, weight=1)]
            arrivals = ([0] * 16 + [250] * 16 + [500] * 8,)
        case["baseline"].update(batch=16, concurrency=16, max_num_seqs=16)
        case["space"] = {k: [v] for k, v in case["baseline"].items()}
        case["space"]["max_num_batched_tokens"] = [4096, 8192]
        case["traffic"] = []
        case["baseline_goals"] = []
        f.ref = []
        for i, (work, times) in enumerate(zip(case["workloads"], arrivals)):
            case["traffic"].append(
                dict(
                    workload_sha256=digest(work),
                    concurrency=len(times),
                    arrivals_ms=times,
                    cache_hit_rate=0,
                )
            )
            case["baseline_goals"].append(
                dict(
                    workload_sha256=digest(work),
                    max_ttft_ms=goal,
                    max_tpot_ms=500,
                    min_throughput_tps=5,
                )
            )
            answer = digest(list(range(work["output_tokens"])))
            f.ref.append(
                [
                    dict(id=k, prompt_sha256=digest([i, k]), answer_sha256=answer)
                    for k in range(len(times))
                ]
            )
        f.space = switch_space.enumerate_space(case)
        f.policy.update(
            references=list(map(digest, f.ref)),
            case_sha256=digest(case),
            output_mode="exact",
            ttft_ratio=ratio,
        )
        request = f.plan()["decision"]["request"]
        raw = f.simulate(request)
        cell = raw["cells"][0]
        raw.update(protocol=evidence.jc.ARRIVALS, cells=[cell])
        cell.update(reference=f.ref, workload_sha256=digest(case["workloads"]))
        for j, pair in enumerate(cell["pairs"]):
            for arm in pair:
                control = arm["arm"] == "control"
                arm["requests"] = []
                for i, (work, times) in enumerate(zip(case["workloads"], arrivals)):
                    group = []
                    for k, at in enumerate(times):
                        # Only the very last arrival changes. first_ms already includes queue time.
                        late = not control and j in slow_rounds and i == 0 and k == len(times) - 1
                        group.append(
                            dict(
                                **f.ref[i][k],
                                input_tokens=work["input_tokens"],
                                tokens=work["output_tokens"],
                                finish="stop",
                                cached_tokens=0,
                                arrival_ms=at,
                                dispatch_ms=at + (99 if late else 0),
                                first_ms=100 if late else (2 if control or waves else 1),
                                last_ms=238 if control else 118,
                                end_ms=240 if control else 120,
                            )
                        )
                    arm["requests"].append(group)
        return f.plan([raw])

    def assert_rejected(self, result, *, relative=False, absolute=False):
        row = result["observations"][0]
        self.assertEqual(row["hard_failures"], [])
        self.assertGreater(row["gain"], 0)
        self.assertFalse(row["screening_pass"])
        self.assertEqual(row["relative_pass"], relative)
        self.assertEqual(row["absolute_pass"], absolute)
        self.assertLess(row["margins"][0], 0)
        self.assertGreaterEqual(min(row["margins"][1:]), 0)
        self.assertIsNone(result["best_screened"])
        self.assertIsNone(result["best_review_candidate"])

    def test_interleaved_last_request_breaks_first_token_deadline(self):
        result = self.replay({3})
        trace = result["observations"][0]["cells"][0]["trace"]["treatment"]
        self.assertEqual([x["queue_p95_ms"] for x in trace], [0, 0, 99])
        self.assertEqual([x["ttft_ms"] for x in trace], [1, 1, 100])
        note = result["decision"]["arrival_followup"]
        self.assertEqual(note["focus"], "check_client_dispatch")
        self.assertEqual(note["axes"], ["max_num_seqs", "concurrency", "dp"])
        self.assertEqual(note["queue_delta_ms"], 99)
        self.assertEqual(note["post_dispatch_delta_ms"], -1)
        self.assertFalse(note["causal"])
        self.assertEqual(result["observations"][0]["margins"][0], -49)
        self.assert_rejected(result)

    def test_absolute_limit_still_applies_with_a_loose_relative_goal(self):
        self.assert_rejected(self.replay({3}, ratio=100), relative=True)

    def test_relative_limit_still_applies_with_a_loose_absolute_goal(self):
        self.assert_rejected(self.replay({3}, goal=200), absolute=True)

    def test_last_eight_of_forty_can_regress_every_time_with_equal_global_p95(self):
        result = self.replay({1, 2, 3}, waves=True)
        trace = result["observations"][0]["cells"][0]["trace"]
        # 39 of 40 complete their first token in 2 ms. In the last eight, P95 is the max.
        for side in ("control", "treatment"):
            self.assertEqual([x["ttft_ms"] for x in trace[side]], [2, 2, 2])
        panel = result["observations"][0]["arrival_tail"]
        self.assertEqual(panel["width"], 16)
        self.assertEqual([r["samples"] for r in panel["cohorts"]], [48, 48, 24])
        self.assertEqual(panel["pooled"][0]["treatment"]["ttft_ms"], 2)
        self.assertEqual(panel["worst"]["band"], 2)
        self.assertEqual(
            panel["worst"]["treatment"], dict(ttft_ms=100, queue_ms=99, post_dispatch_ms=1)
        )
        self.assertNotIn("prompt_sha256", str(panel))
        self.assert_rejected(result)

    def test_fast_arrivals_and_slow_warmup_do_not_block_review(self):
        for slow in (set(), {0}):
            with self.subTest(slow=slow):
                result = self.replay(slow)
                row = result["observations"][0]
                self.assertTrue(row["screening_pass"])
                self.assertNotIn("arrival_followup", result["decision"])
                self.assertEqual(result["best_review_candidate"], row["candidate"])


class PhysicalWindows(unittest.TestCase):
    def test_only_declarations_of_offline_traffic_can_have_synchronized_steps(self):
        case, cfg, batch = example()
        declared = dict(case, arrival_steps=steps.SCHEMA)
        for bad in [
            dict(declared, traffic=None),
            dict(declared, arrival_steps=True),
            dict(declared, rewrite_reserves_sha256=digest(1)),
        ]:
            with self.assertRaises(ValueError):
                tail.check_mode(bad, dict(scope="offline"))
        with self.assertRaises(ValueError):
            tail.check_mode(declared, dict(scope="service"))
        with self.assertRaises(ValueError):
            tail.windows(case, cfg, batch)
        for key in ("arrival_steps", " Arrival_Tail "):
            with self.assertRaisesRegex(ValueError, "arrival evidence"):
                fixed._check_config({"settings": {key: steps.SCHEMA}}, "fixture")

    def test_mixed_decode_and_prefill_charge_one_interval_and_keep_the_bubbles(self):
        case, cfg, batch = example()
        jobs = tail.layout(case)
        groups = {}
        parts = steps.verify(case, cfg, batch)
        tail.collect(groups, jobs, 3, batch["requests"], "control", parts, 3)
        # TP2 lanes overlap; PP2 stages leave a gap. Two 0.30 ms mixed steps.
        self.assertEqual(groups[0, 1]["control"][0][0], [3, 0.125, 0, 0.60, 0, 2.275])
        self.assertEqual(groups[0, 0]["control"][0][0], [1, 0.125, 0.3, 0, 0, 0.575])

    def test_exclude_own_decode_and_other_replicas_even_with_early_emissions(self):
        rows = [[dict(first_ms=5, arrival_ms=0, dispatch_ms=0)] * 3]
        intervals = [
            dict(replica=0, prefill=[(0, 1000000)], decode=[(2000000, 4000000)]),
            dict(replica=0, prefill=[], decode=[(3000000, 4500000)]),
            dict(replica=1, prefill=[], decode=[(0, 5000000)]),
        ]
        groups = {}
        tail.collect(groups, [(0, i) for i in range(3)], 1, rows, "treatment", intervals, 3)
        self.assertEqual(groups[0, 0]["treatment"][0][0], [5, 0, 1, 0, 1.5, 2.5])
        self.assertEqual(groups[1, 0]["treatment"][0][0], [5, 0, 0, 0, 2, 3])
        self.assertEqual(groups[2, 0]["treatment"][0][0], [5, 0, 0, 0, 0, 5])

    def test_followup_requires_observed_steps_and_does_not_assign_causality(self):
        control = dict(ttft_ms=1, queue_ms=0, post_dispatch_ms=1, **dict.fromkeys(tail.PHASES, 0))
        for traced, k, focus in [
            (False, 0, "collect_step_clocks"),
            (True, 0, "check_prefill_schedule"),
            (True, 1, "check_decode_overlap"),
            (True, 2, "check_decode_overlap"),
            (True, 3, "review_unclassified_time"),
        ]:
            treatment = dict(control, ttft_ms=5, post_dispatch_ms=5)
            treatment[tail.PHASES[k]] = 4
            worst = dict(workload=0, band=None, margin=-1, control=control, treatment=treatment)
            panel = dict(traced=traced, worst=worst)
            with self.assertRaisesRegex(ValueError, "matched witness"):
                tail.followup(panel)
            note = tail.followup(panel, dict(control=control, treatment=treatment))
            self.assertEqual(note["focus"], focus)
            self.assertFalse(note["causal"])

    def test_order_statistics_match_full_sort_for_interleaved_classes_and_ties(self):
        rng = Random(719)
        for width in [1, 5, 8, 16, 128]:
            for repeats in [3, 10]:
                counts = [19, 20, 21, 80]
                jobs = sorted((i, j) for i, n in enumerate(counts) for j in range(n))
                rng.shuffle(jobs)
                groups = {}
                full = {}
                cells = [dict(trace={a: [] for a in tail.ARMS}) for _ in counts]
                for arm in tail.ARMS:
                    for _ in range(repeats):
                        rows = [
                            [
                                dict(
                                    first_ms=rng.randint(1, 100),
                                    arrival_ms=0,
                                    dispatch_ms=rng.random(),
                                )
                                for j in range(n)
                            ]
                            for n in counts
                        ]
                        tail.collect(groups, jobs, width, rows, arm, None, repeats)
                        for k, (i, j) in enumerate(jobs):
                            for band in [k // width, None]:
                                full.setdefault((i, band, arm), []).append(rows[i][j]["first_ms"])
                        for i, rs in enumerate(rows):
                            p = sorted(r["first_ms"] for r in rs)[(95 * len(rs) - 1) // 100]
                            cells[i]["trace"][arm].append(dict(ttft_ms=p, start_ms=0, end_ms=101))
                score = dict(relative_pass=True, absolute_pass=None, margins=[1, 1, 1])
                tail.constrain(
                    score,
                    cells,
                    dict(ttft_ratio=1),
                    None,
                    counts,
                    width,
                    [groups[k] for k in sorted(groups)],
                )
                panel = score["arrival_tail"]
                for r in panel["pooled"] + panel["cohorts"]:
                    for arm in tail.ARMS:
                        xs = full[r["workload"], r["band"], arm]
                        self.assertEqual(r[arm]["ttft_ms"], sorted(xs)[(95 * len(xs) - 1) // 100])
                with self.assertRaises(ValueError):
                    tail.constrain(
                        deepcopy(score),
                        cells,
                        dict(ttft_ratio=1),
                        None,
                        counts,
                        width,
                        panel["groups"][:-1],
                    )
