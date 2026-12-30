"""Synthetic ragged batches. No model, prompt file, engine or device."""

from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), str(Path(__file__).parent), *sys.path]):
    import switch_rewrite_capacity as capacity
    import switch_rewrite_metrics_cases as samples
    import switch_space
    from switch_trial import digest


class Capacity(unittest.TestCase):
    def setUp(self):
        self.plan = samples.sample_plan(primary=320, extra=37)
        self.plan["max_tokens"] = 512
        for arm in self.plan["arms"].values():
            arm["devices"] = 4
        self.case = json.loads((ROOT / "configs/switch_joint.json").read_text(encoding="utf-8"))
        self.cfg = self.case["baseline"].copy()
        self.keys = list(self.plan["prompts"])
        self.tokens = dict(
            max_position_embeddings=self.case["model"]["max_position_embeddings"],
            requests={k: dict(input_tokens=1024) for k in self.keys},
        )

    def run_plan(self, **changes):
        return capacity.inspect(self.plan, self.tokens, self.case, dict(self.cfg, **changes))

    def lengths(self, sizes):
        for key, size in zip(self.keys, sizes):
            self.tokens["requests"][key]["input_tokens"] = size

    def test_generic_estimate_misses_full_first_chunk_and_does_not_replace_width(self):
        work = dict(input_tokens=1024, output_tokens=512, batch=16, weight=1)
        self.assertTrue(
            switch_space.estimate(dict(self.case, workloads=[work]), self.cfg)["feasible"]
        )
        before = deepcopy((self.plan, self.tokens, self.case, self.cfg))
        with patch.object(switch_space, "estimate", wraps=switch_space.estimate) as estimator:
            result = self.run_plan()
            self.assertEqual(estimator.call_count, 4)
        self.assertEqual(before, (self.plan, self.tokens, self.case, self.cfg))
        self.assertFalse(
            result["feasible"] or result["deployment_permitted"] or result["service_evidence"]
        )
        self.assertEqual([x["feasible"] for x in result["batches"]], [True, True, False, False])
        self.assertEqual(
            [x["worst_batch"]["first_prefill_tokens"] for x in result["batches"]],
            [1024, 5120, 8192, 16384],
        )
        self.assertIn("first_prefill_budget", result["batches"][2]["reasons"])
        json.dumps(result, allow_nan=False)

    def test_context_is_checked_even_on_last_unpadded_row(self):
        self.lengths([10] * 356 + [9000])
        result = self.run_plan()
        for row in result["batches"]:
            self.assertIn("context", row["reasons"])
            self.assertEqual(row["worst_request"]["line"], 357)
            self.assertEqual(row["worst_request"]["context_headroom"], -296)
            self.assertEqual(row["worst_request"]["section"], "coverage")
        self.lengths([10] * 356 + [8704])
        self.assertTrue(self.run_plan()["feasible"])
        self.assertIn("context", self.run_plan(mtp=1)["reasons"])

    def test_padded_prefix_is_a_real_cost_and_rows_are_ragged(self):
        self.lengths([1000] * 11 + [1] * 341 + [1000] * 5)
        last = self.run_plan(max_num_batched_tokens=12000)["batches"][-1]
        self.assertEqual(last["sections"]["batches"]["worst_batch"]["first_prefill_tokens"], 11005)
        self.assertEqual(last["worst_batch"]["section"], "coverage")
        self.assertEqual(last["worst_batch"]["group"], 3)
        self.assertEqual(last["worst_batch"]["first_prefill_tokens"], 16000)
        self.assertEqual(last["sections"]["coverage"]["padding"], 11)
        self.assertIn("first_prefill_budget", last["reasons"])
        self.assertTrue(self.run_plan(max_num_batched_tokens=16000)["feasible"])

    def test_chunking_and_mixed_decode(self):
        self.lengths([4000] * 357)
        self.assertTrue(self.run_plan(prefill_chunk=256, max_num_batched_tokens=4096)["feasible"])
        self.assertFalse(self.run_plan(prefill_chunk=257, max_num_batched_tokens=4096)["feasible"])
        # Five slots issue 1 + 4*16 first. On the next tick the first slot can
        # decode two positions while four final chunks still need 16 each.
        self.lengths([1] + [32] * 4 + [1] * 352)
        args = dict(batch=5, concurrency=5, max_num_seqs=5, mtp=1, prefill_chunk=16)
        b5 = self.run_plan(max_num_batched_tokens=65, **args)["batches"][1]
        self.assertEqual(b5["reasons"], ["mixed_token_budget"])
        self.assertEqual(b5["worst_batch"]["step_tokens"], 66)
        self.assertTrue(self.run_plan(max_num_batched_tokens=66, **args)["batches"][1]["feasible"])
        self.plan["max_tokens"] = 1
        self.assertTrue(self.run_plan(max_num_batched_tokens=65, **args)["batches"][1]["feasible"])

    def test_event_shortcut_matches_independent_per_tick_oracle(self):
        for inputs in product(range(1, 6), repeat=3):
            for draft, output in product((0, 3), (1, 2, 4)):
                pending = list(inputs)
                remaining = [output - 1] * 3
                peak = 0
                while any(pending):
                    work = []
                    for i, n in enumerate(pending):
                        if n:
                            work.append(min(2, n))
                            pending[i] -= work[-1]
                        elif remaining[i]:
                            work.append(1 + draft)
                            remaining[i] -= 1
                    peak = max(peak, sum(sorted(work)[-2:]))
                self.assertEqual(capacity._group(inputs, 2, 2, draft, output)["step_tokens"], peak)

    def test_whole_prompt_and_case_boundaries(self):
        self.cfg["prefill_chunk"] = 256
        self.assertTrue(self.run_plan()["feasible"])
        self.case["chunked_prefill"] = False
        result = self.run_plan()
        self.assertEqual(result["batches"][-1]["prefill_step_headroom"], 8064 - 16384)
        self.assertIn("first_prefill_budget", result["reasons"])
        for key, value in (("chunked_prefill", 0), ("traffic", []), ("speculation", {})):
            with self.assertRaises(ValueError):
                capacity.inspect(self.plan, self.tokens, dict(self.case, **{key: value}), self.cfg)
        self.tokens["max_position_embeddings"] = 1535
        b1 = self.run_plan()["batches"][0]
        self.assertIn("position_limit_mismatch", b1["reasons"])
        self.assertEqual(b1["worst_request"]["context_headroom"], -1)

    def test_tokenizer_report_pins_and_repeated_prompts(self):
        a, b = self.keys[:2]
        self.plan["prompts"][b] = self.plan["prompts"][a]
        self.tokens.update(
            schema="switch-rewrite-tokenizer/v1",
            request_order_sha256=digest(self.keys),
            tokenizer_bundle_sha256=digest("fixture"),
            config_sha256=self.case["model"]["config_sha256"],
        )
        for k, r in self.tokens["requests"].items():
            r.update(
                prompt_sha256=self.plan["prompts"][k],
                input_ids_sha256=digest(["ids", self.plan["prompts"][k]]),
            )
        self.assertTrue(self.run_plan(prefill_chunk=256)["feasible"])
        self.tokens["requests"][a]["input_ids_sha256"] = digest("drift")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.run_plan()
        del self.tokens["requests"][a]["input_ids_sha256"]
        with self.assertRaises(ValueError):
            self.run_plan()

    def test_dp_balances_request_count_without_dividing_rank_cache_cost(self):
        args = dict(
            tp=2, dp=2, batch=8, max_num_seqs=8, concurrency=16, max_num_batched_tokens=8192
        )
        rows = self.run_plan(**args)["batches"]
        self.assertTrue(all(b["feasible"] for b in rows))
        self.assertEqual(
            [b["worst_batch"]["first_prefill_tokens"] for b in rows], [1024, 3072, 4096, 8192]
        )
        self.assertEqual(
            rows[0]["estimate"]["kv_required_gib"], rows[-1]["estimate"]["kv_required_gib"]
        )
        self.assertIn("concurrency", self.run_plan(**dict(args, concurrency=15))["reasons"])
        self.assertIn("workload_batch", self.run_plan(**dict(args, batch=7))["reasons"])
        self.assertIn("scheduler_capacity", self.run_plan(**dict(args, max_num_seqs=7))["reasons"])
        self.lengths([1024, 1024, 1024, 1, 1] + [1] * 352)
        self.assertIn(
            "first_prefill_budget",
            self.run_plan(**dict(args, max_num_batched_tokens=2500))["batches"][1]["reasons"],
        )

    def test_only_bound_external_fixed_arms_use_ordered_prefill_loads(self):
        arm = "new_optimized"
        self.plan["scope"] = "offline_engine"
        self.tokens.update(
            schema="switch-rewrite-tokenizer/v1",
            request_order_sha256=digest(self.keys),
            tokenizer_bundle_sha256=self.plan["arms"][arm]["tokenizer_sha256"],
            config_sha256=self.case["model"]["config_sha256"],
        )
        for key, row in self.tokens["requests"].items():
            row.update(prompt_sha256=self.plan["prompts"][key], input_ids_sha256=digest([key]))
        cfg = dict(
            self.cfg,
            tp=2,
            dp=2,
            batch=8,
            max_num_seqs=8,
            concurrency=16,
            prefill_chunk=1024,
            max_num_batched_tokens=2048,
        )
        self.lengths([900, 900] + [100] * 355)
        case = dict(self.case, target_replicas=True)

        def inspect(profile=case, name=arm):
            return capacity.inspect(self.plan, self.tokens, profile, cfg, arm=name)

        bound = inspect()
        self.assertTrue(bound["feasible"], bound["reasons"])
        self.assertEqual(bound["round_robin_arm"], arm)
        batch = bound["batches"][-1]
        self.assertEqual(batch["prefill_step_headroom"], 448)
        for section in batch["sections"].values():
            self.assertEqual(section["worst_prefill"]["first_prefill_tokens"], 1600)
        for report in (
            inspect(self.case),
            inspect(name=None),
            inspect(name="new_native"),
            inspect(dict(self.case, coordinated_dp=True)),
            inspect(dict(case, target_replicas=1)),
            inspect(dict(case, arrival_steps=[])),
            inspect(dict(case, model=dict(case["model"], framework="unknown"))),
        ):
            self.assertNotIn("round_robin_arm", report)
            self.assertEqual(report["reasons"], ["first_prefill_budget"])
            worst = report["batches"][-1]
            self.assertEqual(worst["worst_prefill"]["first_prefill_tokens"], 2400)
            self.assertEqual(
                worst["worst_context_batch"]["aligned_context_tokens_per_replica"],
                batch["worst_context_batch"]["aligned_context_tokens_per_replica"],
            )
            self.assertEqual(worst["estimate"], batch["estimate"])
        self.lengths([900, 100, 900])
        packed = inspect()
        self.assertEqual(packed["reasons"], ["first_prefill_budget"])
        self.assertEqual(packed["batches"][-1]["worst_prefill"]["first_prefill_tokens"], 2400)

    def test_round_robin_uses_one_replica_per_tick_even_after_slots_retire(self):
        for inputs in product((1, 2, 4, 5), repeat=5):
            for dp, output in product((2, 3, 8), (1, 2, 4)):
                lanes = (len(inputs) + dp - 1) // dp
                tick = 0
                remaining = list(inputs)
                decode = [output - 1] * len(inputs)
                while any(remaining):
                    loads = [0] * dp
                    for i, n in enumerate(remaining):
                        if n:
                            loads[i % dp] += min(n, 2)
                            remaining[i] -= min(n, 2)
                        elif decode[i]:
                            loads[i % dp] += 3
                            decode[i] -= 1
                    tick = max(tick, max(loads))
                group = capacity._group(inputs, lanes, 2, 2, output, routed_dp=dp)
                self.assertEqual(group["step_tokens"], tick)
        for invalid in (False, 0, 3):
            with self.assertRaises(ValueError):
                capacity._group([1] * 5, 3, 2, 0, 4, routed_dp=invalid)

    def test_cache_hbm_topology_and_protocol(self):
        self.cfg["prefill_chunk"] = 256
        self.assertIn("prefix_cache", self.run_plan(prefix_cache=1)["reasons"])
        self.assertIn("arm_devices", self.run_plan(tp=2)["reasons"])
        self.assertIn("devices", self.run_plan(dp=2)["reasons"])
        self.assertIn("mtp_layout", self.run_plan(tp=2, pp=2, mtp=1)["reasons"])
        self.assertIn("token_budget", self.run_plan(max_num_batched_tokens=255)["reasons"])
        self.assertIn("kv_capacity", self.run_plan(kv_cache_gib=4)["reasons"])
        self.case["hardware"]["hbm_gib"] = 20
        self.assertIn("hbm", self.run_plan()["reasons"])

    def test_identity_validation_and_unusable_records(self):
        first = self.keys[0]
        for field, value in (
            ("input_tokens", True),
            ("input_tokens", 0),
            ("prompt_sha256", digest("swap")),
            ("input_ids_sha256", "0" * 64),
        ):
            self.tokens["requests"][first] = {"input_tokens": 1024}
            self.tokens["requests"][first][field] = value
            with self.assertRaises(ValueError):
                self.run_plan()
        self.tokens["requests"][first] = dict(input_tokens=1024)
        for field, value in (
            ("config_sha256", digest("other")),
            ("request_order_sha256", digest(self.keys[::-1])),
        ):
            self.tokens[field] = value
            with self.assertRaises(ValueError):
                self.run_plan()
            del self.tokens[field]
        del self.tokens["requests"][first]
        with self.assertRaises(ValueError):
            self.run_plan()


if __name__ == "__main__":
    unittest.main()
