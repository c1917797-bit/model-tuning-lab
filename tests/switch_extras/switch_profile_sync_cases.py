"""CPU-only synchronization counterexamples on the collector's common clock."""

from copy import deepcopy
import json
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_profile as profile
    import switch_profile_sync as sync


def layout(tp=2, dp=2, lengths=(5, 2, 3)):
    return dict(
        settings=dict(tp=tp, dp=dp, pp=1, mtp=0, prefix_cache=0),
        prompts=[dict(tokens=n) for n in lengths],
    )


class SynchronizedSteps(unittest.TestCase):
    def setUp(self):
        # The earlier-ending three ranks show mainly compute. The fourth
        # starts late and finishes last during Prefill. Its task is clipped.
        self.layout = layout()
        self.bounds = {
            i: {
                2: (start, end, "prefill", 10),
                3: (200, 300 if i < 2 else 260, "decode", 3),
                4: (400, 460 if i < 2 else 500, "decode", 3),
            }
            for i, (start, end) in enumerate(((0, 60), (5, 70), (5, 80), (10, 100)))
        }
        self.events = {
            i: [(0, 100, "compute", "A"), (200, 300, "compute", "B"), (400, 500, "dma", "C")]
            for i in self.bounds
        }
        self.events[3][:1] = [
            (0, 25, "compute", "A"),
            (15, 35, "compute", "A"),
            (25, 100, "comm", "all_reduce"),
            (40, 60, "comm", "all_reduce"),
        ]

    def analyze(self, phases=("prefill", "decode")):
        result = sync.summarize(self.events, self.bounds, self.layout, phases)
        restored = json.loads(json.dumps(result, allow_nan=False))
        self.assertEqual(sync.validate(restored, layout=self.layout, phases=phases), result)
        self.assertEqual(sync.validate(restored), result)
        return result

    def test_local_overlap_does_not_authorize_synchronized_geometry(self):
        for spans in (
            [(0, 6), (5, 11), (7, 13), (8, 14)],
            [(0, 6), (1, 6), (6, 8), (6, 9)],
            [(0, 6), (1, 6), (7, 8), (7, 9)],
        ):
            rows = [dict(start_ns=a, end_ns=b) for a, b in spans]
            sync.check_replica_skew(2, 2, rows)
            for rank, (a, b) in enumerate(spans):
                self.bounds[rank][2] = a, b, "prefill", 10
            with self.assertRaises(ValueError):
                sync.summarize(self.events, self.bounds, self.layout, "prefill")
        for spans in (
            [(0, 6), (6, 11), (7, 13), (8, 14)],
            [(0, 10), (5, 11), (7, 13), (8, 14)],
            [(0, 6), (5, 11), (7, 13)],
        ):
            rows = [dict(start_ns=a, end_ns=b) for a, b in spans]
            with self.assertRaises(ValueError):
                sync.check_replica_skew(2, 2, rows)

    def chunked(self, *, lengths=(5, 2, 3), chunk=2, start=4, loads=None):
        self.layout = layout(lengths=lengths)
        self.layout["settings"].update(
            prefill_chunk=chunk, max_num_batched_tokens=6, max_num_seqs=2, max_model_len=256
        )
        if loads is None:
            loads = (("prefill", 6), ("mixed", 4), ("mixed", 3), ("decode", 3), ("decode", 3))
        for rank in self.bounds:
            self.bounds[rank] = {
                i: (100 * i, 100 * i + 80 - rank, phase, tokens)
                for i, (phase, tokens) in enumerate(loads, start)
            }
            self.events[rank] = [(0, 1000, "compute", "test")]

    def test_multi_pass_mixed_work_uses_the_actual_prefix_on_every_replica(self):
        self.chunked()
        all_phases = ("prefill", "mixed", "decode")
        report = self.analyze(all_phases)
        self.assertEqual(report["schema"], "switch-profile-sync/v2")
        self.assertEqual((report["wall_ns"], report["mixed_ns"]), (400, 0))
        self.assertEqual([r["tokens"] for r in report["steps"]], [6, 4, 3, 3, 3])
        a, b = self.analyze("mixed")["steps"]
        self.assertEqual(a["frame"], [[2, 2, 2, 0], [2, 1, 0, 2], [2, 1, 1, 1]])
        self.assertEqual(a["replica_prefill_tokens"], [3, 0])
        self.assertEqual(a["replica_decode_tokens"], [0, 1])
        self.assertEqual(b["replica_prefill_tokens"], [1, 0])
        self.assertEqual(b["replica_decode_tokens"], [1, 1])
        self.assertEqual(b["replica_context_tokens"], [8, 3])
        self.assertEqual(
            [r["replica_context_tokens"] for r in self.analyze("decode")["steps"]],
            [[9, 4], [11, 5]],
        )
        self.assertEqual(sum(sum(r["replica_prompt_work"]) for r in report["steps"]), 38)
        self.assertEqual(self.analyze("mixed")["wall_ns"], 160)
        with self.assertRaises(ValueError):
            self.analyze(("prefill", "decode"))

    def test_equal_block_counts_have_multiple_pure_prefills_and_no_mixed_window(self):
        self.chunked(
            lengths=(5, 6, 5),
            chunk=3,
            start=3,
            loads=(("prefill", 9), ("prefill", 7), ("decode", 3), ("decode", 3)),
        )
        report = self.analyze()
        self.assertEqual(report["chunks"]["mixed"], 0)
        self.assertEqual(report["steps"][1]["replica_tokens"], [4, 3])
        self.assertEqual(report["steps"][2]["replica_context_tokens"], [10, 6])
        with self.assertRaises(ValueError):
            self.analyze("mixed")

    def test_reject_incomplete_or_reassigned_physical_chunk_steps(self):
        self.chunked()
        for error in ("drop", "label", "tp", "offset", "tail"):
            bounds = deepcopy(self.bounds)
            for rows in bounds.values():
                if error == "drop":
                    del rows[5]
                elif error == "label":
                    rows[6] = (*rows[6][:2], "decode", 3)
                elif error == "tp":
                    rows[5] = (*rows[5][:3], 8)
                elif error == "offset":
                    rows[3] = rows.pop(8)
                else:
                    del rows[8]
            with self.subTest(error=error), self.assertRaises(ValueError):
                sync.summarize(self.events, bounds, self.layout, "prefill")
        mixed = self.analyze("mixed")
        for error in ("order", "context", "chunk", "stale", "partial", "draft"):
            altered = deepcopy(mixed)
            row = altered["steps"][0]
            if error == "order":
                row["frame"].reverse()
            elif error == "context":
                row["replica_context_tokens"][0] += 1
            elif error == "chunk":
                altered["chunks"]["chunk"] = 3
            elif error == "stale":
                altered["chunks"]["warmup"] += 1
            elif error == "partial":
                altered["steps"].pop()
            else:
                row["frame"][1][3] += 1
            with self.subTest(error=error), self.assertRaises(ValueError):
                sync.validate(altered)
        self.layout["settings"]["chunked_prefill"] = False
        with self.assertRaises(ValueError):
            sync.validate(mixed, layout=self.layout)

    def test_tail_exclusive_time_uses_real_clock_and_clips_overlap(self):
        a = self.analyze(["prefill"])
        self.assertEqual(a["wall_ns"], 100)
        self.assertEqual(a["tp_tail_ns"], 20)
        self.assertEqual(a["dp_tail_ns"], 30)
        self.assertEqual(a["start_skew_ns"], 10)
        self.assertEqual(a["unknown_ns"], 10)
        self.assertEqual(a["overlap_ns"], 10)
        self.assertEqual(a["mixed_ns"], 10)
        self.assertEqual(a["features"], dict(compute=0.15, communication=0.65, memory=0, gap=0))
        self.assertEqual(a["dominant"], "communication")
        step = a["steps"][0]
        self.assertEqual(step["tail_ranks"], [3])
        self.assertEqual(step["tail_replicas"], [1])
        self.assertEqual(step["tp_tail_ranks"], [[1], [3]])
        self.assertEqual(step["replica_tokens"], [8, 2])
        self.assertEqual(step["tokens"], 10)
        self.assertEqual(step["token_spread"], 6)
        self.assertEqual(a["load_confounded_ns"], 30)
        self.assertTrue(step["load_confounded"])
        # Attribution is supplementary, and cannot override rank disagreement.
        ranks = [profile._rank(self.events[i], self.bounds[i])["prefill"] for i in self.bounds]
        self.assertEqual(profile._summary(ranks, {})["dominant"], "unknown")

    def test_alternating_slow_replicas_never_cancel_or_charge_between_step_gaps(self):
        a = self.analyze("decode")
        self.assertEqual(a["dp_tail_ns"], 80)
        self.assertEqual(a["wall_ns"], 200)
        self.assertEqual(a["tp_tail_ns"], 0)
        self.assertEqual(a["dominant"], "unknown")
        left, right = a["steps"]
        self.assertEqual(left["tail_ranks"], [0, 1])
        self.assertEqual(right["tail_ranks"], [2, 3])
        self.assertEqual(left["replica_tokens"], [2, 1])
        self.assertEqual(left["replica_context_tokens"], [8, 2])
        self.assertEqual(right["replica_context_tokens"], [10, 3])
        self.assertEqual(self.analyze()["wall_ns"], 300)

    def test_tied_last_ranks_require_simultaneous_agreement(self):
        self.events[1][1:2] = [
            (200, 210, "dma", "A"),
            (210, 240, "compute", "B"),
            (250, 300, "compute", "C"),
        ]
        self.events[0][1:2] = [(200, 240, "compute", "B"), (250, 300, "compute", "C")]
        left = self.analyze(["decode"])["steps"][0]
        self.assertEqual(left["exclusive_ns"]["compute"], 80)
        self.assertEqual(left["exclusive_ns"]["gap"], 10)
        self.assertEqual(left["unknown_ns"], 10)
        self.assertEqual(left["mixed_ns"], 0)
        self.events[0][1:2] = [(200, 240, "comm", "A"), (200, 240, "compute", "B")]
        self.events[1][1:3] = [(200, 240, "comm", "A"), (200, 240, "compute", "B")]
        left = self.analyze("decode")["steps"][0]
        self.assertEqual(left["overlap_ns"], 40)
        self.assertEqual(left["mixed_ns"], 40)
        self.assertEqual(left["exclusive_ns"]["compute"], 50)

    def test_context_can_be_unbalanced_with_equal_decode_token_counts(self):
        self.layout = layout(lengths=(8, 2))
        for rows in self.bounds.values():
            for i in (3, 4):
                rows[i] = (*rows[i][:3], 2)
        a = self.analyze("decode")
        self.assertEqual(a["steps"][0]["token_spread"], 0)
        self.assertEqual(a["load_confounded_ns"], 80)
        self.layout = layout(lengths=(5, 5))
        self.assertEqual(self.analyze("decode")["load_confounded_ns"], 0)

    def test_tp_only_and_private_epoch(self):
        self.layout = layout(tp=4, dp=1)
        a = self.analyze()
        self.assertEqual((a["dp_tail_ns"], a["tp_tail_ns"]), (0, 120))
        # Epochs are unrelated across captures. Keep physical offsets between
        # ranks and phases without publishing an absolute machine timestamp.
        shift = 2**55 + 23
        for i in self.events:
            self.events[i] = [(a + shift, b + shift, *tail) for a, b, *tail in self.events[i]]
            self.bounds[i] = {
                s: (a + shift, b + shift, *tail) for s, (a, b, *tail) in self.bounds[i].items()
            }
        self.assertEqual(self.analyze(), a)

    def test_equal_totals_can_hide_a_prefill_shape_difference(self):
        self.layout = layout(lengths=(2, 6, 4))
        for rows in self.bounds.values():
            rows[2] = (*rows[2][:3], 12)
        first = self.analyze("prefill")["steps"][0]
        self.assertEqual(first["replica_requests"], [2, 1])
        self.assertTrue(first["load_confounded"])
        self.layout = layout(lengths=(2, 3, 4, 3))
        for rows in self.bounds.values():
            for step in (3, 4):
                rows[step] = (*rows[step][:3], 4)
        first = self.analyze("prefill")["steps"][0]
        self.assertEqual(first["replica_tokens"], [6, 6])
        self.assertEqual(first["replica_requests"], [2, 2])
        self.assertEqual(first["replica_prompt_work"], [20, 18])
        self.assertTrue(first["load_confounded"])

    def test_equal_counts_and_moments_can_hide_a_different_length_mix(self):
        # [2, 5, 5] and [3, 3, 6] have equal first and second moments.
        self.layout = layout(lengths=(2, 3, 5, 3, 5, 6))
        for rows in self.bounds.values():
            rows[2] = (*rows[2][:3], 24)
            for step in (3, 4):
                rows[step] = (*rows[step][:3], 6)
        report = self.analyze()
        for step in report["steps"]:
            self.assertEqual(step["replica_requests"], [3, 3])
            self.assertEqual(step["replica_context_tokens"][0], step["replica_context_tokens"][1])
            self.assertEqual(step["replica_prompt_work"], [54, 54])
            self.assertTrue(step["load_confounded"])
        self.assertEqual(report["load_confounded_ns"], report["dp_tail_ns"])
        self.layout = layout(lengths=(2, 5, 5, 2, 5, 5))
        self.assertEqual(self.analyze()["load_confounded_ns"], 0)

    def test_ordered_assignment_controls_shape_risk_without_timing(self):
        lengths = [8192, 128, 8192, 128]
        for phase in ("prefill", "decode"):
            self.assertEqual(sync.length_skew(lengths, 1, phase), 0.0)
            self.assertEqual(sync.length_skew([8192, 128, 128, 8192], 2, phase), 0.0)
            self.assertEqual(sync.length_skew([512, 512], 4, phase), 1.0)
            self.assertGreater(sync.length_skew([2, 3, 5, 3, 5, 6], 2, phase), 0.0)
            self.assertGreater(sync.length_skew([32, 32, 32], 2, phase), 0.0)
        self.assertEqual(sync.length_skew(lengths, 2, "prefill"), (64**2 - 1) / (64**2 + 1))
        self.assertEqual(sync.length_skew(lengths, 2, "decode"), 63 / 65)
        self.assertEqual(lengths, [8192, 128, 8192, 128])
        for args in (([], 1, "decode"), ([True], 2, "decode"), ([2], 0, "prefill"), ([2], 1, "x")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                sync.length_skew(*args)

    def test_interval_sweep_matches_discrete_clock_oracle(self):
        rng = random.Random(101)
        for _ in range(32):
            for rank in self.events:
                # Ties, duplicate streams and tasks crossing phase boundaries.
                self.bounds[rank][2] = (rng.randrange(10), 100, "prefill", 10)
                tasks = [(0, 20, "compute", "local")]
                for _ in range(10):
                    start = rng.randrange(95)
                    tasks.append(
                        (
                            start,
                            start + rng.randrange(1, 105),
                            rng.choice(("comm", "dma", "compute", "other")),
                            "local",
                        )
                    )
                self.events[rank] = sorted(tasks)
            row = self.analyze("prefill")["steps"][0]
            counts = dict.fromkeys((*profile.FEATURES, "mixed", "unknown", "overlap"), 0)
            for t in range(min(m[2][0] for m in self.bounds.values()), 100):
                categories = set()
                common = True
                for rank, events in self.events.items():
                    families = {
                        profile.KINDS.get(k, "unknown") for a, b, k, _ in events if a <= t < b
                    }
                    if t < self.bounds[rank][2][0]:
                        families = {"unknown"}
                    categories.add("mixed" if len(families) > 1 else next(iter(families), "gap"))
                    common &= {"communication", "compute"} <= families
                counts["overlap"] += int(common)
                counts["unknown" if len(categories) > 1 else categories.pop()] += 1
            for key in ("mixed", "unknown", "overlap"):
                self.assertEqual(row[key + "_ns"], counts.pop(key))
            self.assertEqual(row["exclusive_ns"], counts)

    def test_reject_unauditable_windows_or_totals(self):
        for fault in ("empty", "mismatch", "no_overlap", "wrong_load", "cross_step"):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                b = deepcopy(self.bounds)
                if fault == "empty":
                    del b[2]
                elif fault == "mismatch":
                    del b[0][2]
                elif fault == "no_overlap":
                    b[3][2] = (70, 100, "prefill", 10)
                elif fault == "cross_step":
                    b[3][3] = (99, 260, "decode", 3)
                else:
                    for rank in b.values():
                        rank[3] = (200, 300, "decode", 6)
                sync.summarize(self.events, b, self.layout, ["prefill", "decode"])

    def test_derived_fields_and_prompts_cannot_be_substituted(self):
        result = self.analyze()
        for key, value in (
            ("tail_ranks", [0]),
            ("replica_requests", [1, 2]),
            ("replica_prompt_work", [34, 5]),
            ("tp_tail_ns", 5),
            ("load_confounded", False),
            ("tokens", 20),
            ("replica_context_tokens", [2, 8]),
            ("unknown_ns", 20),
            ("overlap_ns", 99),
            ("step", True),
            ("offset_ns", 1),
            ("device", 3),
        ):
            changed = deepcopy(result)
            changed["steps"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                sync.validate(changed)
        for kwargs in (
            dict(layout=layout(1, 4)),
            dict(layout=layout(lengths=(2, 5, 3))),
            dict(phases=["prefill"]),
        ):
            with self.assertRaises(ValueError):
                sync.validate(result, **kwargs)
        changed = deepcopy(result)
        changed["features"]["compute"] += 0.01
        with self.assertRaises(ValueError):
            sync.validate(changed)
