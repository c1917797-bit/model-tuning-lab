"""Counterexamples for exposing rank tails without double-counting concurrent steps."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_rewrite_execution as execution
    import switch_rewrite_timing as timing
    from switch_trial import digest
finally:
    sys.path.pop(0)


def _rank(rank, replica, stage, lane, *steps):
    return dict(
        rank=rank,
        replica=replica,
        stage=stage,
        lane=lane,
        steps=[dict(start_ns=a, end_ns=b, slots=slots) for a, b, slots in steps],
    )


def _group(ends, *ranks):
    return dict(
        start_ns=100, requests=[dict(end_ns=t) for t in ends], execution=dict(ranks=list(ranks))
    )


def _mixed():
    return _group(
        [135, 160],
        _rank(
            0,
            0,
            0,
            0,
            (110, 120, [[0, 2, 0, 1], [1, 2, 0, 0]]),
            (125, 130, [[0, 0, 2, 1], [1, 1, 0, 1]]),
            (140, 150, [[1, 0, 1, 2]]),
        ),
    )


def _tokens(row):
    return (
        row["first_output_tokens"],
        row["decode_committed_tokens"],
        row["decode_scheduled_tokens"],
        row["continued_prefill_tokens"],
    )


class RewriteTiming(unittest.TestCase):
    def test_verified_three_way_phase_overlap_and_solo_tp_exposure(self):
        group = _group([180, 165, 165, 170])
        rows = group["requests"]
        for i, (inputs, tokens, first, last) in enumerate(
            ((2, 2, 141, 171), (2, 2, 121, 161), (2, 2, 129, 156), (4, 1, 156, 156))
        ):
            rows[i].update(
                request_sha256=digest(["row", i]),
                input_ids_sha256=digest(["input", i]),
                first_ns=first,
                visible_ns=[first, last] if tokens > 1 else [first],
                last_ns=last,
                tokens=tokens,
                input_tokens=inputs,
            )
        ranks = group["execution"]["ranks"]
        for dp, intervals in enumerate(
            (
                ((120, 150, 155), (140, 150, 170)),
                ((115, 125, 130), (120, 125, 160)),
                ((115, 132, 138), (128, 132, 155)),
            )
        ):
            scheduled = [dp] if dp < 2 else [2, 3]
            inputs = digest(
                [[j, rows[j]["request_sha256"], rows[j]["input_ids_sha256"]] for j in scheduled]
            )
            first = [[j, 2, 0, int(j != 3)] for j in scheduled]
            second = [[j, 2 if j == 3 else 0, 0, 1] for j in scheduled]
            for lane, (a, b, c) in enumerate(intervals):
                rank = _rank(len(ranks), dp, 0, lane, (110, a, first), (b, c, second))
                ranks.append(dict(rank, inputs_sha256=inputs))
        sample, activation = digest("sample"), digest("activation")
        group["execution"].update(
            schema=execution.SCHEMA,
            sample_sha256=sample,
            activation_sha256=activation,
            group_index=0,
        )
        cfg = dict(
            tp=2,
            pp=1,
            dp=3,
            batch=4,
            max_num_seqs=4,
            prefill_chunk=2,
            mtp=0,
            max_num_batched_tokens=10,
            prefix_cache=0,
        )
        execution.verify(group, cfg, chunked=True, sample=sample, activation=activation, index=0)
        result = timing.analyze(group)
        self.assertEqual(_tokens(result["phases"]["prefill"]), (3, 0, 0, 0))
        self.assertEqual(_tokens(result["phases"]["mixed"]), (1, 1, 1, 2))
        self.assertEqual(_tokens(result["phases"]["decode"]), (0, 2, 2, 0))
        # All three phases are live on [132,140). Do not count this span twice as overlap.
        self.assertEqual((result["active_union_ns"], result["phase_overlap_ns"]), (60, 30))
        self.assertEqual((result["tp_tail_upper_ns"], result["tp_solo_tail_ns"]), (55, 10))
        for phase, upper, exclusive, tail in (
            ("prefill", 30, 15, 25),
            ("decode", 45, 15, 40),
            ("mixed", 23, 0, 17),
        ):
            p = result["phases"][phase]
            self.assertEqual(
                (p["exposure_upper_ns"], p["exclusive_ns"], p["tp_tail_upper_ns"]),
                (upper, exclusive, tail),
            )
        summary = timing.aggregate([result, result])
        self.assertEqual((summary["tp_tail_upper_ns"], summary["tp_solo_tail_ns"]), (110, 20))
        self.assertEqual(summary["phases"]["decode"]["worst_tail"]["tail_ns"], 30)

    def test_pp_dp_overlap_idle_replica_and_early_finish(self):
        ranks = []
        for dp, pp, a, b, c, d in (
            (0, 0, 110, 135, 155, 170),
            (0, 1, 120, 145, 160, 175),
            (1, 0, 110, 125, 130, 180),
            (1, 1, 120, 130, 140, 190),
        ):
            ranks.append(
                _rank(len(ranks), dp, pp, 0, (a, b, [[dp, 4, 0, 1]]), (c, d, [[dp, 0, 0, 1]]))
            )
        ranks.extend([_rank(4, 2, 0, 0), _rank(5, 2, 1, 0)])
        group = _group([180, 200], *ranks)
        old = deepcopy(group)
        out = timing.analyze(group)
        self.assertEqual(group, old)
        self.assertEqual(out["status"], "complete")
        # Prefill [110,145), decode [130,190). Only 80 ns of the 100 ns batch is active.
        self.assertEqual(
            (out["wall_ns"], out["active_union_ns"], out["phase_overlap_ns"]), (100, 80, 15)
        )
        self.assertEqual(
            (out["leading_gap_ns"], out["internal_gap_ns"], out["trailing_gap_ns"]), (10, 0, 10)
        )
        p, d = [out["phases"][k] for k in ("prefill", "decode")]
        self.assertEqual((p["exposure_upper_ns"], p["exclusive_ns"]), (35, 20))
        self.assertEqual((d["exposure_upper_ns"], d["exclusive_ns"]), (60, 45))
        self.assertEqual((p["steps"], p["prefill_tokens"], d["committed_tokens"]), (2, 8, 2))
        self.assertEqual(_tokens(p), (2, 0, 0, 0))
        self.assertEqual(_tokens(d), (0, 2, 2, 0))
        self.assertIsNone(out["tp_tail_upper_ns"])
        self.assertIsNone(p["worst_tail"])

    def test_mixed_is_a_distinct_step_and_late_slots_drop_out(self):
        group = _mixed()
        out = timing.analyze(group)
        self.assertEqual(
            (out["wall_ns"], out["active_union_ns"], out["internal_gap_ns"]), (60, 25, 15)
        )
        mix = out["phases"]["mixed"]
        self.assertEqual(
            (
                mix["steps"],
                mix["prefill_tokens"],
                mix["draft_tokens"],
                mix["committed_tokens"],
                mix["exposure_upper_ns"],
            ),
            (1, 1, 2, 2, 5),
        )
        self.assertEqual(out["phases"]["decode"]["exposure_upper_ns"], 10)
        # A first output and a decode commit share one window. Two drafts
        # consumed scheduler budget even though neither was accepted.
        self.assertEqual(_tokens(mix), (1, 1, 3, 1))
        self.assertEqual(_tokens(out["phases"]["decode"]), (0, 2, 2, 0))
        group["execution"]["ranks"][0]["steps"][-1]["slots"].append([0, 0, 0, 1])
        with self.assertRaises(ValueError):
            timing.analyze(group)

    def test_multiple_continuations_and_a_zero_output_prompt_across_tp_and_pp(self):
        steps = (
            (110, 115, [[0, 3, 0, 0], [1, 3, 0, 0]]),
            (120, 125, [[0, 3, 0, 1], [1, 3, 0, 0]]),
            (130, 135, [[0, 0, 2, 2], [1, 2, 0, 0]]),
        )
        ranks = [
            _rank(2 * stage + lane, 0, stage, lane, *steps)
            for stage in range(2)
            for lane in range(2)
        ]
        result = timing.analyze(_group([140, 140], *ranks))
        p, m = (result["phases"][k] for k in ("prefill", "mixed"))
        self.assertEqual((p["prefill_tokens"], m["prefill_tokens"]), (12, 2))
        self.assertEqual(_tokens(p), (1, 0, 0, 6))
        self.assertEqual(_tokens(m), (0, 2, 3, 2))
        self.assertEqual((result["active_union_ns"], m["exclusive_ns"]), (15, 5))

    def test_reused_slots_reset_between_groups_and_v1_requires_replay(self):
        group = _mixed()
        a = timing.analyze(group)
        self.assertEqual(a["schema"], "switch-rewrite-timing/v2")
        b = timing.analyze(json.loads(json.dumps(group)))
        self.assertEqual(a, b)
        total = timing.aggregate([a, b])
        self.assertEqual(_tokens(total["phases"]["prefill"]), (2, 0, 0, 0))
        self.assertEqual(_tokens(total["phases"]["mixed"]), (2, 2, 6, 2))
        self.assertEqual(_tokens(total["phases"]["decode"]), (0, 4, 4, 0))
        with self.assertRaisesRegex(ValueError, "schema"):
            timing.aggregate([a, dict(b, schema="switch-rewrite-timing/v1")])
        for field, value in (
            ("first_output_tokens", None),
            ("decode_committed_tokens", True),
            ("decode_committed_tokens", 0),
            ("decode_scheduled_tokens", 2),  # Drafts alone omit the base decode token.
            ("decode_scheduled_tokens", 4),
            ("continued_prefill_tokens", 2),
        ):
            bad = deepcopy(b)
            bad["phases"]["mixed"][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                timing.aggregate([a, bad])

    def test_invalid_prefill_or_speculation_cannot_change_the_token_split(self):
        for change in (
            [1, 1, 1, 1],  # Draft on the final prefill chunk.
            [1, 1, 0, 2],  # Multiple first outputs.
            [1, 0, 0, 1],  # Decode without a first output.
            [0, 1, 0, 1],  # Prefill after the first output.
            [0, 0, 1, 3],  # More committed than scheduled.
        ):
            group = _mixed()
            group["execution"]["ranks"][0]["steps"][1]["slots"][change[0]] = change
            with self.subTest(change=change), self.assertRaises(ValueError):
                timing.analyze(group)

    def test_latest_finish_is_not_a_slow_kernel_and_idle_time_is_not_tail(self):
        # Equal service times, very different starts. [125,140) belongs to nobody.
        out = timing.analyze(
            _group(
                [170],
                *[
                    _rank(i, 0, 0, i, (a, a + 10, [[0, 2, 0, 1]]))
                    for i, a in enumerate((110, 115, 140))
                ],
            )
        )
        p = out["phases"]["prefill"]
        self.assertEqual(
            (p["max_start_skew_ns"], p["max_finish_skew_ns"], p["max_duration_skew_ns"]),
            (30, 30, 0),
        )
        self.assertEqual((p["tp_tail_upper_ns"], p["worst_tail"]["rank"]), (10, 2))
        self.assertEqual((out["active_union_ns"], out["internal_gap_ns"]), (25, 15))

    def test_parallel_tp_tail_windows_also_use_a_union_and_ties_are_not_stragglers(self):
        ranks = []
        for dp, pp, start in ((0, 0, 110), (0, 1, 115), (1, 0, 120), (1, 1, 125)):
            for lane, elapsed in enumerate((10, 30)):
                ranks.append(
                    _rank(len(ranks), dp, pp, lane, (start, start + elapsed, [[dp, 1, 0, 1]]))
                )
        group = _group([150, 160], *ranks)
        out = timing.analyze(group)
        p = out["phases"]["prefill"]
        self.assertEqual(p["tp_comparisons"], 4)
        self.assertEqual(p["steps"], 2)
        self.assertEqual((out["active_union_ns"], out["tp_tail_upper_ns"]), (45, 35))
        self.assertEqual(p["tp_tail_upper_ns"], 35)
        self.assertEqual(p["worst_tail"]["tail_ns"], 20)
        group["execution"]["ranks"].reverse()
        self.assertEqual(out, timing.analyze(group))
        tied = timing.analyze(
            _group(
                [150],
                *[
                    _rank(i, 0, 0, i, (110, stop, [[0, 2, 0, 1]]))
                    for i, stop in enumerate((120, 140, 140))
                ],
            )
        )
        self.assertEqual(tied["tp_tail_upper_ns"], 0)
        self.assertIsNone(tied["phases"]["prefill"]["worst_tail"])

    def test_missing_traces_are_unknown_not_zero_and_partial_reports_are_weighted_by_time(self):
        old = timing.analyze(dict(start_ns=100, requests=[dict(end_ns=150)]))
        self.assertEqual(old["status"], "unavailable")
        self.assertIsNone(old["active_union_ns"])
        self.assertIsNone(old["phases"])
        a = timing.analyze(_mixed())
        b = timing.analyze(_group([120], _rank(0, 0, 0, 0, (101, 119, [[0, 2, 0, 1]]))))
        combined = timing.aggregate(iter((a, old, b)))
        self.assertEqual(combined["status"], "partial")
        self.assertEqual((combined["groups"], combined["traced_groups"]), (3, 2))
        self.assertEqual((combined["wall_ns"], combined["traced_wall_ns"]), (130, 80))
        self.assertEqual((combined["active_union_ns"], combined["phase_overlap_ns"]), (43, 0))
        self.assertEqual(combined["phases"]["prefill"]["exposure_upper_ns"], 28)
        self.assertEqual(_tokens(combined["phases"]["prefill"]), (2, 0, 0, 0))
        self.assertEqual(_tokens(combined["phases"]["mixed"]), (1, 1, 3, 1))
        self.assertEqual(combined, timing.aggregate([timing.aggregate([a, old]), b]))
        self.assertNotIn('"slots"', json.dumps(combined, allow_nan=False))

    def test_malformed_trace_must_not_silently_degrade(self):
        for error in ("duplicate", "mismatch", "overlap", "outside", "bool", "empty"):
            group = _mixed()
            ranks = group["execution"]["ranks"]
            steps = ranks[0]["steps"]
            if error == "duplicate":
                ranks.append(deepcopy(ranks[0]))
            elif error == "mismatch":
                ranks.append(dict(deepcopy(ranks[0]), rank=1, lane=1))
                ranks[1]["steps"][1]["slots"][1][1] += 1
            elif error == "overlap":
                steps[1]["start_ns"] = 119
            elif error == "outside":
                steps[0]["start_ns"] = 99
            elif error == "bool":
                steps[0]["slots"][0][1] = True
            else:
                steps[1]["slots"] = []
            with self.subTest(error=error), self.assertRaises(ValueError):
                timing.analyze(group)


if __name__ == "__main__":
    unittest.main()
