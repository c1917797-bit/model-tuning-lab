"""Cold arrival timing in the joint planner. Numerical fixtures, no serving measurements."""

import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_joint_rank as rank
    from switch_trial import digest


TP4 = dict(
    tp=4,
    dp=1,
    pp=1,
    batch=32,
    concurrency=32,
    max_num_seqs=32,
    max_num_batched_tokens=16384,
    max_model_len=9216,
    prefill_chunk=1024,
    graph=0,
    mtp=0,
    gdn=0,
    prefix_cache=0,
    kv_cache_gib=16,
)
DP2 = dict(TP4, tp=2, dp=2)
ESTIMATE = dict(devices=4, headroom_gib=20)


def offered(burst, shift=0):
    loads = [dict(batch=n, input_tokens=128, output_tokens=16, weight=1) for n in (1, 5, 8, 16)]
    times = iter(([0] * 29 if burst else [21 * i for i in range(29)]) + [630])
    return dict(
        baseline=dict(TP4, kv_cache_gib=24),
        hardware=dict(devices=4, hbm_gib=64),
        workloads=loads,
        batch_timeout_ms=0,
        price=dict(card_seconds=2000, prefill_tps=1000, decode_tps=100, setup_s=1),
        traffic=[
            dict(
                workload_sha256=digest(w),
                concurrency=w["batch"],
                cache_hit_rate=0,
                arrivals_ms=[shift + next(times) for _ in range(w["batch"])],
            )
            for w in loads
        ],
    )


def profile(comm):
    return dict(
        features=dict(communication=comm, memory=0, compute=1 - comm, gap=0),
        dominant="communication" if comm > 0.5 else "compute",
    )


def distance(case):
    # A traffic-only column cancels from the RBF kernel between layout choices.
    return math.dist(*(rank.encode(case, cfg, profile(0.75)) for cfg in (TP4, DP2)))


class ArrivalBurst(unittest.TestCase):
    def test_equal_offer_cost_and_zero_wait_still_change_layout_distance(self):
        spread, burst = offered(False), offered(True)
        for cfg in (TP4, DP2):
            for case in (spread, burst):
                self.assertEqual(rank.traffic.request_count(case), 30)
                self.assertEqual(rank.traffic.quote_ns(case, cfg, 3), 328_640_000_000)
                self.assertEqual(
                    [r["queue_p95_ms"] for r in rank.traffic.demand(case, cfg)], [0] * 4
                )
        self.assertNotAlmostEqual(distance(spread), distance(burst))

    def test_communication_hypothesis_uses_times_across_all_four_classes(self):
        def hint(case, comm):
            return rank.priority(case, DP2, profile(comm), ESTIMATE)["hints"][
                "less_collective_work"
            ]

        spread, burst = offered(False), offered(True)
        for case in (spread, burst):
            self.assertEqual(hint(case, 0), 0)
            self.assertAlmostEqual(hint(case, 0.75), 3 * hint(case, 0.25))
        # TP4 -> TP2 halves the collective width. The 29-way burst fills
        # both lanes even for class 1. Only class 16 has a final singleton.
        self.assertAlmostEqual(hint(spread, 0.75), 0.75 / 2)
        self.assertAlmostEqual(hint(burst, 0.75), 0.75 * (1 - 1 / (4 * 16 * 2)))
        burst["workloads"][-1]["weight"] = 3
        burst["traffic"][-1]["workload_sha256"] = digest(burst["workloads"][-1])
        self.assertAlmostEqual(hint(burst, 0.75), 0.75 * (1 - 3 / (6 * 16 * 2)))

    def test_prefill_budget_interaction_remains_visible_with_a_single_replica(self):
        smaller = dict(TP4, max_num_batched_tokens=8192)
        distances = []
        for burst in (False, True):
            case = offered(burst)
            for cfg in (TP4, smaller):
                packing = rank.priority(case, cfg, profile(0.75), ESTIMATE)["offered_packing"]
                self.assertEqual(packing["dp_fill"], 1)
                self.assertIs(packing["measured"], False)
            distances.append(
                math.dist(*(rank.encode(case, cfg, profile(0.75)) for cfg in (TP4, smaller)))
            )
        self.assertNotAlmostEqual(*distances)

    def forecasts(self, case):
        # Two failed observations on TP4, then two equally priced layouts.
        # Reuse the signed margins as a control, never as a serving label.
        p = profile(0.75)
        items = {}
        for cfg in (dict(TP4, kv_cache_gib=18), dict(TP4, kv_cache_gib=20), TP4, DP2):
            key = digest(cfg)
            items[key] = dict(
                candidate=key,
                settings=cfg,
                memory=dict(route="review", evidence=[]),
                transfer=None,
                **rank.traffic.quote(case, cfg, 3),
                **rank.priority(case, cfg, p, ESTIMATE),
            )
        history = [
            dict(
                candidate=k,
                hard_failures=[],
                margins=m,
                evidence=digest([case, k]),
                content_sha256=digest([case, k, m]),
            )
            for k, m in zip(items, [[-0.1, 0.2, -0.25], [0.3, -0.25, 0.4]])
        ]
        decision = rank.select(case, items, p, dict(scope="offline", budget=4), history)
        self.assertEqual(decision["method"], "two")
        # Match by candidate, independent of the order or the selected winner.
        rows = {r["candidate"]: r["predicted_margins"] for r in decision["ranking"]}
        self.assertEqual(rows.keys(), {digest(TP4), digest(DP2)})
        return rows

    def test_two_step_predictions_depend_on_bursts_but_not_clock_origin(self):
        forecasts = []
        for burst in (False, True):
            case, shifted = offered(burst), offered(burst, shift=37)
            self.assertAlmostEqual(distance(case), distance(shifted))
            self.assertEqual(
                rank.traffic.quote_ns(shifted, DP2, 3) - rank.traffic.quote_ns(case, DP2, 3),
                37_000_000 * 4 * (4 + 4),
            )
            values = self.forecasts(case)
            self.assertEqual(values, self.forecasts(shifted))
            forecasts.append(values[digest(DP2)])
        self.assertGreater(math.dist(*forecasts), 1e-8)
