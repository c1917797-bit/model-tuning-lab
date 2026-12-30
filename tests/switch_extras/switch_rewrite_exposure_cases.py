"""Cross-rank counterexamples using only synthetic integer clocks and classifier labels."""

from copy import deepcopy
import json
from pathlib import Path
from random import Random
import sys
import unittest

import switch_rewrite_execution_cases as protocol
from switch_rewrite_timing_cases import _group, _mixed, _rank

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_rewrite_exposure as exposure
    import switch_rewrite_timing as timing
    from switch_profile import ms
finally:
    sys.path.pop(0)


def _tp():
    first = [[0, 3, 0, 1]]
    last = [[0, 0, 0, 1]]
    group = _group(
        [190],
        _rank(0, 0, 0, 0, (110, 130, first), (150, 180, last)),
        _rank(1, 0, 0, 1, (110, 140, first), (150, 180, last)),
    )
    tasks = [
        [
            [(110, 120, "compute", "matmul"), (115, 125, "comm", "allreduce")],
            [(150, 175, "comm", "allreduce")],
        ],
        [
            [
                (110, 120, "compute", "matmul"),
                (120, 132, "dma", "memcpy"),
                (132, 135, *ms.classify("MatMulAllReduce", "AIC", "")),
            ],
            [(150, 175, "compute", "matmul"), (160, 170, "dma", "memcpy")],
        ],
    ]
    return group, tasks


class RewriteExposure(unittest.TestCase):
    def test_intervals_not_rank_sums_or_pairwise_overlaps(self):
        group, tasks = _tp()
        before = deepcopy((group, tasks))
        result = exposure.analyze(group, tasks)
        self.assertEqual((group, tasks), before)
        self.assertEqual((result["wall_ns"], result["task_union_ns"]), (90, 50))
        self.assertEqual(
            result["buckets"],
            dict(
                compute_ns=5,
                comm_ns=0,
                dma_ns=7,
                unknown_ns=3,
                overlap_ns=35,
                unobserved_ns=10,
                gap_ns=30,
            ),
        )
        self.assertEqual(result["tp_tail"], result["tp_solo_tail"])
        self.assertEqual(result["tp_tail"]["dma_ns"], 2)
        self.assertEqual(result["tp_tail"]["unknown_ns"], 3)
        self.assertEqual(result["tp_tail"]["unobserved_ns"], 5)
        self.assertEqual(result["phases"]["decode"]["buckets"]["overlap_ns"], 25)
        self.assertEqual(result["phases"]["prefill"]["tp_tail"], result["tp_tail"])
        hot = {r["name"]: r for r in result["hotspots"]}
        self.assertEqual(hot["fused_collective"]["family"], "unknown")
        self.assertEqual(hot["matmul"]["task_sum_ns"], 45)
        self.assertEqual(hot["matmul"]["label_only_ns"], 5)
        self.assertEqual(hot["matmul"]["exclusive_ns"], 0)
        self.assertEqual(hot["memcpy"]["tp_solo_tail_ns"], 2)
        self.assertEqual(result["ranks"][0]["hotspots"][0]["task_sum_ns"], 35)
        self.assertTrue(result["has_unknown"])
        self.assertEqual(result, json.loads(json.dumps(result)))

    def test_foreign_compute_cannot_be_charged_to_a_tp_tail_without_tasks(self):
        first, other, last = [[0, 1, 0, 1]], [[1, 1, 0, 1]], [[1, 0, 0, 1]]
        group = _group(
            [140, 140],
            _rank(0, 0, 0, 0, (110, 120, first)),
            _rank(1, 0, 0, 1, (110, 130, first)),
            _rank(2, 1, 0, 0, (110, 120, other), (120, 130, last)),
            _rank(3, 1, 0, 1, (110, 120, other), (120, 130, last)),
        )
        tasks = [[[]], [[]], [[], [(120, 130, "compute", "gemm")]], [[], []]]
        out = exposure.analyze(group, tasks)
        self.assertEqual(out["phases"]["overlap"]["buckets"]["compute_ns"], 10)
        self.assertEqual(out["tp_tail"]["unobserved_ns"], 10)
        self.assertEqual(out["tp_tail"]["compute_ns"], 0)
        self.assertEqual(out["hotspots"][0]["exclusive_ns"], 0)
        self.assertEqual(sum(out["tp_solo_tail"].values()), 0)
        self.assertEqual(out["partially_observed_ns"], 10)

    def test_verified_dp_pp_tp_early_stop_and_mixed_overlap(self):
        group = protocol.example()
        protocol.verify(group)
        tasks = {
            r["rank"]: {
                i: [(s["start_ns"], s["end_ns"], "comm", "allreduce")]
                for i, s in enumerate(r["steps"])
            }
            for r in group["execution"]["ranks"]
        }
        result = exposure.analyze(group, tasks)
        sched = timing.analyze(group)
        self.assertEqual(result["task_union_ns"], sched["active_union_ns"])
        self.assertEqual(result["buckets"]["comm_ns"], sched["active_union_ns"])
        self.assertEqual(result["tp_tail"]["comm_ns"], sched["tp_tail_upper_ns"])
        self.assertEqual(result["tp_solo_tail"]["comm_ns"], sched["tp_solo_tail_ns"])
        self.assertEqual(result["phases"]["overlap"]["buckets"]["comm_ns"], 10)
        self.assertEqual(result["phases"]["mixed"]["buckets"]["comm_ns"], 0)
        # All ten mixed nanoseconds overlap a different replica. Its work still ran once.
        logical = result["logical_work"]
        self.assertNotIn("overlap", logical)
        self.assertEqual(sum(r["first_output_tokens"] for r in logical.values()), 5)
        self.assertEqual(sum(r["prefill_tokens"] for r in logical.values()), 17)
        self.assertEqual(logical["mixed"]["continued_prefill_tokens"], 4)
        self.assertEqual(logical["mixed"]["decode_scheduled_tokens"], 4)
        self.assertEqual(logical["mixed"]["decode_committed_tokens"], 4)
        self.assertEqual(logical["mixed"]["first_output_tokens"], 1)
        self.assertEqual(result["hotspots"][0]["label_only_ns"], result["task_union_ns"])
        self.assertLess(result["task_union_ns"], result["hotspots"][0]["task_sum_ns"])

    def test_one_unknown_task_and_no_tp_comparison(self):
        tasks = [[[], [(125, 130, "other", "op_0123456789")], []]]
        result = exposure.analyze(_mixed(), tasks)
        self.assertEqual(result["phases"]["mixed"]["buckets"]["unknown_ns"], 5)
        self.assertEqual(result["taskless_steps"], 2)
        self.assertIsNone(result["tp_solo_tail"])
        self.assertIsNone(result["phases"]["mixed"]["tp_tail"])
        self.assertEqual(result["hotspots"][0]["exclusive_ns"], 5)
        self.assertEqual(result["task_union_ns"], 5)

    def test_idle_replica_and_overlapping_duplicates_are_not_unique_exposure(self):
        group = _mixed()
        group["execution"]["ranks"].append(_rank(1, 1, 0, 0))
        matmul = (110, 120, "compute", "matmul")
        out = exposure.analyze(group, [[[matmul, matmul], [], []], []])
        self.assertEqual(out["task_union_ns"], 10)
        self.assertEqual(out["hotspots"][0]["task_sum_ns"], 20)
        self.assertEqual(out["hotspots"][0]["label_only_ns"], 10)
        self.assertEqual(out["hotspots"][0]["exclusive_ns"], 0)
        self.assertEqual(sum(out["ranks"][1]["buckets"].values()), 0)
        self.assertEqual(out["partially_observed_ns"], 0)

    def test_sweep_against_per_nanosecond_enumeration(self):
        # A tiny independent oracle exercises tied endpoints, multiple streams,
        # mixed steps and simultaneous tails in distinct replicas and stages.
        group = protocol.example()
        ranks = group["execution"]["ranks"]
        end = max(row["end_ns"] for row in group["requests"])
        rng = Random(181)
        families = ("dma", "comm", "compute", "other")
        for _ in range(12):
            tasks = []
            for rank in ranks:
                work = []
                for step in rank["steps"]:
                    row = []
                    for _ in range(rng.randrange(5)):
                        a = rng.randrange(step["start_ns"], step["end_ns"])
                        b = rng.randint(a + 1, step["end_ns"])
                        family = rng.choice(families)
                        row.append((a, b, family, "op"))
                    work.append(row)
                tasks.append(work)
            actual = exposure.analyze(group, tasks)
            empty = dict.fromkeys(actual["buckets"], 0)
            total, tails, solos = empty.copy(), empty.copy(), empty.copy()

            def kind(ops):
                if not ops:
                    return "unobserved_ns"
                if len(ops) > 1:
                    return "overlap_ns"
                family = next(iter(ops))
                return ("unknown" if family == "other" else family) + "_ns"

            for t in range(group["start_ns"], end):
                live = 0
                in_tail = False
                ops, suffix = set(), set()
                for i, rank in enumerate(ranks):
                    for j, step in enumerate(rank["steps"]):
                        if step["start_ns"] <= t < step["end_ns"]:
                            live += 1
                            here = {f for a, b, f, _ in tasks[i][j] if a <= t < b}
                            ops.update(here)
                            # In this verified TP2 fixture the sibling is i XOR 1.
                            if ranks[i ^ 1]["steps"][j]["end_ns"] <= t:
                                in_tail = True
                                suffix.update(here)
                total[kind(ops) if live else "gap_ns"] += 1
                if in_tail:
                    tails[kind(suffix)] += 1
                    if live == 1:
                        solos[kind(suffix)] += 1
            self.assertEqual(actual["buckets"], total)
            self.assertEqual(actual["tp_tail"], tails)
            self.assertEqual(actual["tp_solo_tail"], solos)

    def test_aggregate_preserves_labels_and_rank_identity(self):
        group, tasks = _tp()
        first = exposure.analyze(group, tasks)
        second = exposure.analyze(group, [[[], []], [[], []]])
        result = exposure.aggregate(iter([first, second]))
        self.assertEqual(result["groups"], 2)
        self.assertEqual(result["logical_work"]["decode"]["decode_scheduled_tokens"], 2)
        self.assertEqual(result["logical_work"]["prefill"]["prefill_tokens"], 6)
        self.assertEqual(result["wall_ns"], 180)
        self.assertEqual(sum(result["buckets"].values()), result["wall_ns"])
        self.assertEqual(result["hotspots"], first["hotspots"])
        self.assertEqual(result["ranks"][1]["hotspots"], first["ranks"][1]["hotspots"])
        self.assertEqual(result["tp_tail"]["unobserved_ns"], 15)
        self.assertEqual(exposure.aggregate([result]), result)
        second["ranks"][0]["lane"] = 1
        with self.assertRaises(ValueError):
            exposure.aggregate([first, second])

    def test_incomplete_or_duplicate_work_cannot_enter_profile(self):
        row = exposure.analyze(_mixed(), [[[], [], []]])
        for key in ("first_output_tokens", "decode_scheduled_tokens", "committed_tokens"):
            bad = deepcopy(row)
            bad["logical_work"]["mixed"][key] += 1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "timing tokens"):
                exposure.aggregate([row, bad])
        extra = deepcopy(row)
        extra["logical_work"]["overlap"] = extra["logical_work"]["mixed"]
        with self.assertRaisesRegex(ValueError, "timing phases"):
            exposure.aggregate([extra])
        with self.assertRaisesRegex(ValueError, "exposure schema"):
            exposure.aggregate([dict(row, schema="switch-rewrite-exposure/v1")])
        with self.assertRaisesRegex(ValueError, "timing phases"):
            exposure.aggregate([dict(row, logical_work=None)])

    def test_missing_rank_bounds_clipping_and_clock_types_fail(self):
        group, tasks = _tp()
        for bad in (tasks[:1], {False: tasks[0], 1: tasks[1]}, [tasks[0], []]):
            with self.assertRaises(ValueError):
                exposure.analyze(group, bad)
        for event in (
            (109, 120, "compute", "matmul"),
            (110, 131, "compute", "matmul"),
            (111, 111, "compute", "matmul"),
            (110.0, 115, "compute", "matmul"),
            (110, 120, "skip", "host"),
            (110, 120, "compute", "/private/path"),
        ):
            changed = deepcopy(tasks)
            changed[0][0] = [event]
            with self.subTest(event=event), self.assertRaises(ValueError):
                exposure.analyze(group, changed)
        with self.assertRaises(ValueError):
            exposure.analyze(_group([180]), [])


if __name__ == "__main__":
    unittest.main()
