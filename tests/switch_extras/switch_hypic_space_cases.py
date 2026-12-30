"""Synthetic scheduling checks only. The replay floor does not establish a cache hit."""

import json
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import switch_space as space
    from switch_trial import digest


def replay_case():
    case = json.loads((ROOT / "configs/switch_joint.json").read_bytes())
    base = case["baseline"]
    base.update(
        batch=16,
        concurrency=16,
        max_num_seqs=16,
        max_model_len=40960,
        kv_cache_gib=24,
        max_num_batched_tokens=40960,
        prefill_chunk=1024,
    )
    case["space"] = {k: [v] for k, v in base.items()}
    case["space"]["max_num_batched_tokens"] = [16384, 16391, 16392, 40960]
    w = dict(input_tokens=32768, output_tokens=1024, batch=16, weight=1)
    case["workloads"] = [w]
    case["hypic_replay"] = dict(
        schema="switch-hypic-replay/v1",
        implementation_sha256=digest("synthetic replay"),
        workloads=[dict(workload_sha256=digest(w), shared_prefix_tokens=16384, seam_sink_tokens=8)],
    )
    return case


class ReplaySpace(unittest.TestCase):
    def setUp(self):
        self.case = replay_case()
        self.base = self.case["baseline"]
        self.replay = self.case["hypic_replay"]
        self.row = self.replay["workloads"][0]

    def check_floor(self, floor):
        below = space.estimate(self.case, dict(self.base, max_num_batched_tokens=floor - 1))
        self.assertFalse(below["feasible"])
        self.assertEqual(below["reason"], "replay_budget")
        exact = space.estimate(self.case, dict(self.base, max_num_batched_tokens=floor))
        self.assertTrue(exact["feasible"])
        self.assertEqual(exact["replay_floor_tokens"], floor)

    def test_consumers_need_suffix_and_seam_even_when_prefill_is_chunked(self):
        self.assertEqual(space.token_floor(self.case, self.base, 32768), 1024)
        old = space.estimate(self.case, dict(self.base, max_num_batched_tokens=16384))
        self.assertFalse(old["feasible"])
        self.assertEqual(old["reason"], "replay_budget")
        self.check_floor(16392)
        self.row["seam_sink_tokens"] = 0
        self.check_floor(16384)

    def test_shorter_prompt_can_have_the_longest_private_suffix(self):
        small = dict(self.case["workloads"][0], input_tokens=23552, batch=1)
        self.case["workloads"].append(small)
        other = dict(workload_sha256=digest(small), shared_prefix_tokens=4096, seam_sink_tokens=2)
        self.replay["workloads"].append(other)
        self.check_floor(19458)
        other["shared_prefix_tokens"] = 16384
        self.check_floor(16392)

    def test_prune_before_the_trial_cap_even_if_the_base_is_outside_the_domain(self):
        self.case["max_trials"] = 1
        for budgets in ([16384, 16391, 16392, 40960], [16391, 16392]):
            with self.subTest(budgets=budgets):
                self.case["space"]["max_num_batched_tokens"] = budgets
                design = space.enumerate_space(self.case)
                self.assertEqual(
                    design["candidates"], [dict(self.base, max_num_batched_tokens=16392)]
                )
                self.assertEqual(design["estimates"][0]["replay_floor_tokens"], 16392)
                self.assertEqual(design["baseline_estimate"]["replay_floor_tokens"], 16392)

    def test_domain_reduction_matches_exhaustive_search(self):
        # Exhaust the small grid without calling the planner or its floor
        # calculation to decide which points to expect.
        self.case.update(max_trials=4096, max_candidates=128)
        widths = [512, 1024, 4096, 8192, 16384, 16391, 16392, 19458, 32768, 40960]
        self.case["space"].update(
            max_num_batched_tokens=widths,
            prefix_cache=[0, 1],
            mtp=[0, 1],
            prefill_chunk=[1024, 8192],
            batch=[16, 32],
        )
        checked = accepted = 0
        for shared, seam, chunked in product((8, 1024, 16384, 32760), (0, 1, 7), (True, False)):
            self.row.update(shared_prefix_tokens=shared, seam_sink_tokens=seam)
            self.case["chunked_prefill"] = chunked
            plan = space.enumerate_space(self.case)
            expected = set()
            chunks = [1024, 8192] if chunked else [1024]
            for width, c, bs, cache, mtp in product(widths, chunks, [16, 32], [0, 1], [0, 1]):
                cfg = dict(
                    self.base,
                    max_num_batched_tokens=width,
                    prefill_chunk=c,
                    batch=bs,
                    prefix_cache=cache,
                    mtp=mtp,
                )
                if cfg == self.base:
                    continue
                checked += 1
                if (
                    cache
                    or mtp
                    or bs > 16
                    or width < max(32768 - shared + seam, c if chunked else 32768)
                ):
                    continue
                expected.add(digest(cfg))
            meta = plan["hypic_replay"]
            self.assertEqual(
                meta["original_alternatives"], sum(meta["pruned"].values()) + plan["space_size"]
            )
            self.assertEqual(plan["evaluated"], plan["space_size"])
            self.assertEqual({digest(r) for r in plan["candidates"]}, expected)
            accepted += len(expected)
        self.assertEqual((checked, accepted), (2856, 104))

    def test_no_candidate_budget_fits(self):
        self.case["space"]["max_num_batched_tokens"] = [16384, 16391]
        design = space.enumerate_space(self.case)
        self.assertEqual(design["candidates"], [])
        self.assertEqual(design["estimates"], [])

    def test_baseline_must_also_admit_the_same_replay(self):
        self.base["max_num_batched_tokens"] = 16384
        with self.assertRaisesRegex(ValueError, "replay_budget"):
            space.enumerate_space(self.case)

    def test_ordinary_space_is_independent_and_whole_prompt_limit_still_applies(self):
        self.case["chunked_prefill"] = False
        cfg = dict(self.base, max_num_batched_tokens=16392)
        self.assertEqual(space.estimate(self.case, cfg)["reason"], "token_budget")
        self.case.pop("hypic_replay")
        self.case["chunked_prefill"] = True
        for change in ({}, dict(prefix_cache=1), dict(mtp=1)):
            with self.subTest(change=change):
                cfg = dict(self.base, max_num_batched_tokens=16384, **change)
                self.assertTrue(space.estimate(self.case, cfg)["feasible"])

    def test_replay_disallows_native_prefix_cache_and_mtp(self):
        for key in ("prefix_cache", "mtp"):
            with self.subTest(key=key):
                self.assertFalse(space.estimate(self.case, dict(self.base, **{key: 1}))["feasible"])

    def test_missing_fields_or_stale_workload_binding(self):
        for target in (self.replay, self.row):
            for name in list(target):
                with self.subTest(name=name), patch.dict(target):
                    del target[name]
                    with self.assertRaises(ValueError):
                        space.estimate(self.case, self.base)
        self.case["workloads"][0]["output_tokens"] += 1
        with self.assertRaises(ValueError):
            space.enumerate_space(self.case)

    def test_bad_declarations(self):
        for target, key, values in (
            (self.replay, "schema", ("other",)),
            (self.replay, "implementation_sha256", ("invalid", "0" * 64, False)),
            (self.replay, "workloads", ([], [self.row, self.row], None)),
            (self.row, "workload_sha256", (digest("other"),)),
            (self.row, "shared_prefix_tokens", (True, 0, 16384.0, 32768, 32769)),
            (self.row, "seam_sink_tokens", (False, -1, 8.0, 16384, 16385)),
        ):
            for value in values:
                with self.subTest(key=key, value=value), patch.dict(target, {key: value}):
                    with self.assertRaises(ValueError):
                        space.estimate(self.case, self.base)
