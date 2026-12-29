"""Cross-check whole-prompt admission in search and synthetic fixed batches."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), str(Path(__file__).parent), *sys.path]):
    import switch_rewrite_capacity_cases as fixed
    import switch_rewrite_search as repair
    import switch_space as space


class CapacityGuard(unittest.TestCase):
    def setUp(self):
        self.fixture = fixed.Capacity()
        self.fixture.setUp()
        self.case = self.fixture.case
        self.case["chunked_prefill"] = False
        self.cfg = self.fixture.cfg

    def test_longest_whole_prompt_must_fit_one_tick(self):
        self.assertEqual(self.cfg["max_num_batched_tokens"], 8064)
        self.assertEqual(space.estimate(self.case, self.cfg).get("reason"), "token_budget")
        with self.assertRaisesRegex(ValueError, "infeasible baseline: token_budget"):
            space.enumerate_space(self.case)
        exact = dict(self.cfg, max_num_batched_tokens=8192)
        self.assertTrue(space.estimate(self.case, exact)["feasible"])
        self.assertTrue(space.estimate(dict(self.case, chunked_prefill=True), self.cfg)["feasible"])
        for bad in (0, "false", None):
            with self.assertRaisesRegex(ValueError, "chunked_prefill"):
                space.estimate(dict(self.case, chunked_prefill=bad), self.cfg)

    def test_prefill_peak_is_independent_of_longest_context(self):
        self.case["workloads"] = [
            dict(input_tokens=1000, output_tokens=1280, batch=1, weight=1),
            dict(input_tokens=1500, output_tokens=1, batch=2, weight=1),
        ]
        for n in (1499, 1500):
            cfg = dict(self.cfg, max_num_batched_tokens=n, prefill_chunk=1)
            self.assertEqual(space.estimate(self.case, cfg)["feasible"], n == 1500)
        cfg["max_model_len"] = 2279
        self.assertEqual(space.estimate(self.case, cfg)["reason"], "context")

    def test_disabled_chunk_neither_vetoes_nor_masks_a_fixed_batch(self):
        self.fixture.lengths([7] * 357)
        plan = self.fixture.run_plan(max_num_batched_tokens=128)
        self.assertTrue(plan["feasible"], plan["reasons"])
        self.assertEqual(
            [b["worst_batch"]["step_tokens"] for b in plan["batches"]], [7, 35, 56, 112]
        )
        tiny = self.fixture.run_plan(max_num_batched_tokens=128, prefill_chunk=1)
        self.assertEqual(plan["batches"], tiny["batches"])
        self.fixture.lengths([1] * 357)
        fail = self.fixture.run_plan(max_num_batched_tokens=63, mtp=1)
        self.assertEqual(fail["reasons"], ["token_budget"])
        self.assertTrue(self.fixture.run_plan(max_num_batched_tokens=64, mtp=1)["feasible"])

    def test_last_row_whole_prompt_and_per_rank_cache(self):
        self.fixture.lengths([7] * 356 + [83])
        caches = []
        for tp, dp, pp in ((4, 1, 1), (2, 2, 1), (2, 1, 2)):
            with self.subTest(tp=tp, dp=dp, pp=pp):
                layout = dict(tp=tp, dp=dp, pp=pp)
                peaks = [83 + 7 * ((w - 1) // dp) for w in (1, 5, 8, 16)]
                rows = self.fixture.run_plan(max_num_batched_tokens=peaks[-1], **layout)["batches"]
                self.assertEqual([r["worst_prefill"]["first_prefill_tokens"] for r in rows], peaks)
                self.assertTrue(all(r["feasible"] for r in rows))
                self.assertEqual(rows[-1]["worst_request"]["line"], 357)
                estimate = rows[-1]["estimate"]
                caches.append(estimate["cache_bytes"]["total"])
                self.assertTrue(
                    all(r["estimate"]["cache_bytes"] == estimate["cache_bytes"] for r in rows)
                )
                blocked = self.fixture.run_plan(max_num_batched_tokens=peaks[-1] - 1, **layout)[
                    "batches"
                ]
                self.assertEqual(
                    [r["reasons"] for r in blocked], [[], [], [], ["first_prefill_budget"]]
                )
                small = self.fixture.run_plan(
                    max_num_batched_tokens=peaks[-1], kv_cache_gib=8, **layout
                )
                self.assertEqual(small["reasons"], [] if tp == 4 else ["kv_capacity"])
        self.assertEqual(len(caches), 3)
        self.assertEqual(caches[1], 2 * caches[0])
        self.assertLess(caches[2], caches[1])

    def test_repair_uses_real_fixed_batch_peak_under_disabled_chunking(self):
        self.fixture.lengths([7] * 356 + [83])
        self.case["space"] = {"prefill_chunk": [1], "max_num_batched_tokens": [187, 188]}
        cfg = dict(self.cfg, max_num_batched_tokens=180)
        report = repair.suggest(self.fixture.plan, self.fixture.tokens, self.case, cfg)
        self.assertEqual(report["changes"], {"max_num_batched_tokens": 188})
        self.assertEqual(report["examined"], 2)
        self.assertEqual(report["worst_step_headroom"], 0)
        self.assertFalse(report["measured"] or report["deployment_permitted"])

    def test_search_does_not_spend_trials_on_an_inactive_axis(self):
        self.case["baseline"]["max_num_batched_tokens"] = 8192
        axes = self.case["space"] = {k: [v] for k, v in self.case["baseline"].items()}
        axes["max_num_batched_tokens"] = [8064, 8192, 9000]
        for domain, representative in (([1, 1024, 2048], 1024), ([1, 2048], 1)):
            axes["prefill_chunk"] = domain
            before = deepcopy(self.case)
            report = space.enumerate_space(self.case)
            self.assertEqual(self.case, before)
            self.assertEqual((report["space_size"], report["evaluated"]), (2, 2))
            self.assertEqual(report["rejected"], {"token_budget": 1})
            self.assertEqual(
                report["candidates"],
                [dict(self.cfg, max_num_batched_tokens=9000, prefill_chunk=representative)],
            )
        axes["prefill_chunk"] = [0]
        with self.assertRaisesRegex(ValueError, "prefill_chunk"):
            space.enumerate_space(self.case)


if __name__ == "__main__":
    unittest.main()
