"""Cross-check physical rank windows using a small independent scheduling oracle."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_ascend_host as host
    import switch_profile_chunks as chunks
    import switch_reprofile as rp
    import switch_reprofile_incident as incident
    from switch_trial import digest


CFG = dict(
    tp=2,
    dp=2,
    pp=1,
    mtp=0,
    prefix_cache=0,
    max_model_len=512,
    max_num_seqs=2,
    max_num_batched_tokens=6,
    prefill_chunk=3,
)


def layout(lengths):
    prompts = [dict(sha256=digest([i, n]), tokens=n) for i, n in enumerate(lengths)]
    return dict(
        settings=CFG,
        prompts=prompts,
        inputs_sha256=[digest([p["sha256"] for p in prompts[i::2]]) for i in range(2)],
        grant_sha256=digest("grant"),
        clock_sha256=digest("clock"),
        lease_sha256=digest("lease"),
        resources=list(range(4)),
        ranks=[
            dict(
                rank=i,
                replica=i // 2,
                local_rank=i % 2,
                device=i % 2,
                physical=i,
                activation_sha256=digest(["active", i]),
                worker_sha256=digest(["worker", i]),
            )
            for i in range(4)
        ],
    )


class ChunkTraversal(unittest.TestCase):
    def test_equal_counts_require_distinct_positions_and_phases(self):
        lengths = [2, 7, 7]
        split = chunks.build(lengths, CFG)
        self.assertEqual(split, dict(warmup=4, prefill=1, mixed=2, passes=3, chunk=3))
        first = [[0, 2, 2, 1], [0, 3, 3, 0], [0, 3, 3, 0]]
        second = [[2, 1, 0, 2], [3, 3, 3, 0], [3, 3, 3, 0]]
        third = [[3, 1, 0, 3], [6, 1, 1, 1], [6, 1, 1, 1]]
        fourth = [[4, 1, 0, 4], [7, 1, 0, 2], [7, 1, 0, 2]]
        expected = [first, second, third, fourth] * 2 + [[[5, 1, 0, 5], [8, 1, 0, 3], [8, 1, 0, 3]]]
        plan = rp._protocol("step", digest("runtime"), digest(CFG), 4, 4, 1, 2, mixed=2)
        phases = ["warmup"] * 4 + ["prefill", "mixed", "mixed", "decode", "decode"]
        self.assertEqual(rp._schedule(plan), phases)
        windows = []
        for i, frame in enumerate(expected):
            self.assertEqual(chunks.phase(split, i), phases[i])
            self.assertEqual(chunks.frame(lengths, split, i), frame)
            rows = []
            for r in range(4):
                local = deepcopy(frame[r // 2 :: 2])
                rows.append(
                    dict(
                        step=i,
                        run_id="step",
                        phase=phases[i],
                        rank=r,
                        device=r % 2,
                        tokens=sum(s[1] for s in local),
                        slots=local,
                        start_ns=20 * i + r,
                        end_ns=20 * i + r + 10,
                    )
                )
            windows.append(rows)
        shape = layout(lengths)
        rp._check_rows(plan, windows, layout=shape)
        # A local tail and a local decode have identical widths. Even re-signing
        # the altered slot data must not let it through the scheduler replay.
        for change in (
            lambda w: w[6][0]["slots"].reverse(),
            lambda w: w[6][2]["slots"][0].__setitem__(2, 0),
            lambda w: w[6][1]["slots"][0].__setitem__(1, True),
            lambda w: w[1][3]["slots"][0].__setitem__(0, 4),
            lambda w: w[7][0]["slots"][1].__setitem__(3, 1),
            lambda w: w[6][3].update(phase="decode"),
            lambda w: w[6][0].pop("slots"),
            lambda w: w.pop(5),
        ):
            bad = deepcopy(windows)
            change(bad)
            with self.assertRaises(ValueError):
                rp._check_rows(plan, bad, layout=shape)
        with self.assertRaises(ValueError):
            rp._check_rows(dict(plan, mixed=1, prefill=2), windows, layout=shape)
        with self.assertRaises(ValueError):
            rp._check_rows(plan, windows)

    def test_bound_host_preflight_preserves_slot_count_and_full_context(self):
        prompts = [list(range(n)) for n in (2, 7, 7)]
        host._profile_capacity(prompts, CFG, True, bind_layout=True)
        for cfg in (
            dict(CFG, pp=2),
            dict(CFG, mtp=1),
            dict(CFG, prefix_cache=1),
            dict(CFG, max_num_seqs=1),
            dict(CFG, max_num_batched_tokens=4),
            dict(CFG, max_model_len=135),
            dict(CFG, dp=4),
        ):
            with self.subTest(settings=cfg), self.assertRaises(ValueError):
                host._profile_capacity(prompts, cfg, True, bind_layout=True)
        for extra in (dict(bind_layout=False), dict(vocab_size=6, bind_layout=True)):
            with self.assertRaises(ValueError):
                host._profile_capacity(prompts, CFG, True, **extra)
        with self.assertRaises(ValueError):
            host._profile_capacity(prompts, CFG, False, bind_layout=True)
        # DP0 sees six positions even though the total of eight fits two budgets of five.
        with self.assertRaises(ValueError):
            chunks.build([7, 2, 7], dict(CFG, max_num_batched_tokens=5))

    def test_all_steps_and_reserve_at_limit(self):
        lengths = [2, 250]
        plan = chunks.build(lengths, dict(CFG, prefill_chunk=2))
        self.assertEqual(plan["warmup"], 126)
        self.assertEqual(chunks.frame(lengths, plan, 254), [[129, 1, 0, 129], [253, 1, 0, 5]])
        with self.assertRaises(ValueError):
            chunks.frame(lengths, plan, 255)
        with self.assertRaises(ValueError):
            chunks.build([2, 251], dict(CFG, prefill_chunk=2))
        for mixed, decode in ((124, 5), (125, 4), (True, 4), (-1, 4)):
            with self.assertRaises(ValueError):
                rp._protocol("run", digest(1), digest(2), 4, 126, 1, decode, mixed=mixed)
        self.assertIsNone(chunks.build([2, 3], CFG))

    def test_large_chunked_receipt_fits_the_reader_without_losing_slots(self):
        # Even with four decode steps, indentation alone can put a legal
        # 64-rank batch over the 16 MiB replay limit.
        lengths = [125] * 16
        cfg = dict(CFG, tp=64, dp=1, max_num_seqs=16, max_num_batched_tokens=16, prefill_chunk=1)
        split = chunks.build(lengths, cfg)
        plan = rp._protocol("wide", digest(1), digest(cfg), 64, 126, 125, 4, mixed=0)
        windows = []
        for i, phase in enumerate(rp._schedule(plan)):
            slots = chunks.frame(lengths, split, i)
            stamp = 10**18 + i * 100
            windows.append(
                [
                    dict(
                        step=i,
                        run_id="wide",
                        phase=phase,
                        rank=r,
                        device=r,
                        tokens=16,
                        slots=slots,
                        start_ns=stamp + r,
                        end_ns=stamp + r + 10,
                    )
                    for r in range(64)
                ]
            )
        record = dict(plan=plan, windows=windows, status="collected")
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "receipt.json"
            rp._write(path, rp._encode(record))
            self.assertLess(path.stat().st_size, 16 * 1024**2)
            self.assertEqual(json.loads(path.read_bytes()), record)
        small = dict(record, windows=windows[:1])
        with patch.object(rp, "RECEIPT_LIMIT", len(rp._encode(small))):
            with self.assertRaisesRegex(ValueError, "exceeds replay limit"):
                rp._encode(small)

    def test_failed_mixed_capture_must_replay_the_correct_failure_range(self):
        plan = rp._protocol("step", digest("runtime"), digest(CFG), 4, 4, 1, 2, mixed=2)

        def verify(stage, completed):
            raw = dict(
                schema="switch-reprofile/v1",
                status="failed",
                plan=plan,
                stage=stage,
                error_type="ValueError",
                completed_steps=completed,
                deployment_permitted=False,
            )
            pin = raw["receipt_sha256"] = digest(raw)
            incident._collector(
                dict(
                    collector=raw,
                    collector_sha256=pin,
                    stage="collect",
                    run_id="step",
                    runtime_sha256=digest("runtime"),
                    treatment_sha256=digest(CFG),
                    devices=4,
                )
            )

        for count in (5, 6, 7):
            verify("mixed", count)
        for count in (4, 8):
            with self.assertRaisesRegex(ValueError, "failed collector step"):
                verify("mixed", count)

    def test_independent_per_request_oracle_across_lengths_and_chunks(self):
        for chunk in (1, 2, 3, 7, 16, 128):
            for lengths in ([2, 3, 7], [chunk + 2, 2 * chunk + 1], [2, 5, 11, 15]):
                split = chunks.derive(lengths, chunk)
                if not split:
                    self.assertLessEqual(max(lengths), chunk)
                    continue
                used = [0] * len(lengths)
                visible = [0] * len(lengths)
                for k in range(split["passes"] + 4):
                    expected = []
                    for i, n in enumerate(lengths):
                        pre = min(chunk, max(n - used[i], 0))
                        width = pre or 1
                        if used[i] + width >= n:
                            visible[i] += 1
                        expected.append([used[i], width, pre, visible[i]])
                        used[i] += width
                    actual = chunks.frame(lengths, split, split["warmup"] + k)
                    self.assertEqual(actual, expected)
                self.assertEqual(min(visible), 5)
