"""Adversarial FIFO traces and card-second accounting without an engine."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_traffic as traffic
    from switch_trial import digest
finally:
    sys.path.pop(0)


def scenario(first=(0, 30), second=(2, 34)):
    loads = [
        dict(batch=1, weight=3, input_tokens=100, output_tokens=10),
        dict(batch=1, weight=1, input_tokens=200, output_tokens=30),
    ]
    return dict(
        workloads=loads,
        traffic=[
            dict(
                workload_sha256=digest(w),
                concurrency=len(times),
                arrivals_ms=list(times),
                cache_hit_rate=1.0,
            )
            for w, times in zip(loads, (first, second))
        ],
        batch_timeout_ms=10,
        baseline=dict(batch=2, concurrency=4, dp=1, tp=2, pp=1),
        price=dict(prefill_tps=100, decode_tps=10, setup_s=3, card_seconds=1_000),
    )


def waits(case, **overrides):
    rows = traffic.demand(case, dict(case["baseline"], **overrides))
    return [row["queue_p95_ms"] for row in rows]


class MixedTraffic(unittest.TestCase):
    def test_arrival_groups_weight_the_peak_lane_by_request(self):
        case = scenario([0, 0, 0], [0, 30])
        case["batch_timeout_ms"] = 0
        cfg = dict(case["baseline"], dp=2, prefill_chunk=140)
        # 100,100,100,140 at the same instant occupy two hypothetical lanes
        # with totals 200 and 240. The late request offers only 140 tokens.
        a, b = traffic.demand(case, cfg, packing=True)
        self.assertEqual((a["offered_dp_fill"], a["offered_peak_tokens"]), (1, 240))
        self.assertEqual((b["offered_dp_fill"], b["offered_peak_tokens"]), (0.75, 190))
        self.assertEqual((a["weight"], b["weight"]), (0.75, 0.25))
        case["chunked_prefill"] = False
        a, b = traffic.demand(case, cfg, packing=True)
        self.assertEqual([a["offered_peak_tokens"], b["offered_peak_tokens"]], [300, 250])
        # A one-sequence per replica cap splits the simultaneous burst.
        rows = traffic.demand(case, dict(cfg, max_num_seqs=1), packing=True)
        self.assertAlmostEqual(rows[0]["offered_peak_tokens"], 400 / 3)
        self.assertEqual(rows[1]["offered_peak_tokens"], 200)
        del case["traffic"]
        self.assertEqual(traffic.demand(case, cfg, packing=True), traffic.demand(case, cfg))

    def test_equal_deadline_and_fractional_release_share_one_fifo_partition(self):
        cfg = dict(batch=2, max_num_seqs=2, dp=2, concurrency=2, prefill_chunk=256)
        case = scenario([0, 100], [10, 110.001])
        a, b = traffic.demand(case, cfg, packing=True)
        self.assertEqual([a["offered_dp_fill"], b["offered_dp_fill"]], [0.75, 0.75])
        self.assertEqual([a["offered_peak_tokens"], b["offered_peak_tokens"]], [150, 200])
        self.assertEqual([a["queue_p95_ms"], b["queue_p95_ms"]], [10, 10])

    def test_follow_up_capture_paid_once_on_candidate_devices(self):
        case = scenario()
        cfg = dict(case["baseline"], tp=1, dp=2, pp=2)
        paired = traffic.cost(case, cfg, 3)
        case["price"]["reprofile_s"] = 5
        self.assertAlmostEqual(traffic.cost(case, cfg, 3), paired + 20)
        case["price"]["reprofile_s"] = -1
        with self.assertRaises(ValueError):
            traffic.cost(case, cfg, 3)

    def test_interleaved_batches_share_the_same_clock(self):
        case = scenario()
        self.assertEqual(waits(case), [4, 0])
        self.assertEqual(waits(case, batch=1, dp=2), [4, 0])
        self.assertEqual(waits(case, concurrency=1), [0, 0])
        self.assertEqual(waits(case, max_num_seqs=1), [0, 0])
        rows = traffic.demand(case, case["baseline"])
        self.assertEqual([r["weight"] for r in rows], [0.75, 0.25])
        self.assertEqual([r["load"] for r in rows], [0.5, 0.5])

    def test_idle_holes_timeout_boundary_and_stable_ties(self):
        self.assertEqual(waits(scenario([0, 100], [10, 102])), [10, 0])
        self.assertEqual(waits(scenario([0, 1], [100, 102]), batch=3), [10, 10])
        self.assertEqual(waits(scenario([0, 1], [1])), [1, 10])
        self.assertEqual(waits(scenario([0, 1], [1.01]), batch=3), [1.01, 0])
        self.assertEqual(waits(scenario([0], [1, 30])), [1, 10])

    def test_percentile_per_class_not_maximum(self):
        times = list(range(20))
        self.assertEqual(waits(scenario(times, times[:-1])), [0, 0])

    def test_fractional_deadline_and_zero_timeout(self):
        case = scenario([0.1], [0.4])
        case["batch_timeout_ms"] = 0.3
        first, second = waits(case)
        self.assertAlmostEqual(first, 0.3)
        self.assertEqual(second, 0)
        case["batch_timeout_ms"] = 0
        self.assertEqual(waits(case), [0, 0])

    def test_all_arrivals_and_one_setup_per_arm_per_round(self):
        case = scenario([1000, 3000], [2000, 4000, 4500])
        cfg = dict(case["baseline"], tp=1, dp=2, pp=2, prefix_cache=1)
        # 2*2s + 3*5s of full-rate work, 4.5s of offsets, 3s for setup.
        self.assertEqual(traffic.cost(case, cfg, 2), (19 + 4.5 + 3) * 3 * (2 + 4))
        self.assertEqual(traffic.request_count(case), 5)
        for row in case["traffic"]:
            row["cache_hit_rate"] = 0
        self.assertEqual(traffic.cost(case, cfg, 0), (19 + 4.5 + 3) * (2 + 4))

    def test_implicit_cohorts_still_run_independently(self):
        case = scenario()
        del case["traffic"]
        self.assertEqual(waits(case), [10, 10])
        self.assertEqual(traffic.request_count(case), 2)
        self.assertEqual(traffic.cost(case, case["baseline"], 1), (2 + 5 + 6) * 2 * 4)
        self.assertIsNone(traffic.cost(dict(case, price=None), case["baseline"], 1))

    def test_fail_closed_on_holes_and_invalid_trace(self):
        for override in (
            dict(concurrency=3),
            dict(concurrency=True),
            dict(workload_sha256="wrong"),
            dict(cache_hit_rate=float("nan")),
            dict(arrivals_ms=[0, None]),
            dict(arrivals_ms=[-1, 2]),
            dict(arrivals_ms=[3, 2]),
            dict(arrivals_ms=[0, float("inf")]),
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                case = scenario()
                case["traffic"][0].update(override)
                traffic.cost(case, case["baseline"], 1)
        for row in ({}, None):
            with self.subTest(row=row), self.assertRaises(ValueError):
                case = scenario()
                case["traffic"][0] = row
                waits(case)
        with self.assertRaises(ValueError):
            traffic.request_count(dict(scenario(), traffic=[]))

    def test_invalid_budget_or_capacity(self):
        case = scenario()
        cfg = case["baseline"]
        for bad in (-1, True, 0.5):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                traffic.cost(case, cfg, bad)
        with self.assertRaises(ValueError):
            traffic.cost(case, dict(cfg, dp=0), 1)
        with self.assertRaises(ValueError):
            waits(case, concurrency=0)
        with self.assertRaises(ValueError):
            waits(dict(case, batch_timeout_ms=float("nan")))

    def test_count_rejects_empty_missing_excess_or_undersized_groups(self):
        for size in (0, 65537):
            with self.subTest(size=size), self.assertRaises(ValueError):
                traffic.request_count(scenario(range(size)))
        case = scenario()
        case["workloads"][0]["batch"] = 3
        case["traffic"][0]["workload_sha256"] = digest(case["workloads"][0])
        with self.assertRaises(ValueError):
            traffic.request_count(case)
        del case["traffic"][0]
        with self.assertRaises(ValueError):
            traffic.request_count(case)

    def test_nonfinite_or_missing_price_cannot_reduce_the_budget(self):
        for key, value in (
            ("setup_s", -1),
            ("prefill_tps", 0),
            ("decode_tps", float("inf")),
            ("card_seconds", True),
            ("decode_tps", 1e-320),
        ):
            case = scenario()
            case["price"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                traffic.cost(case, case["baseline"], 1)
        del case["price"]["setup_s"]
        with self.assertRaises(ValueError):
            traffic.cost(case, case["baseline"], 1)
