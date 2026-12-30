"""Synthetic, in-memory token binding and Rank replay. No corpus, weights or engine."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_rewrite_metrics_cases as samples
from switch_rewrite_budget_cases import traced_fixture

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import switch_rewrite_capacity as capacity
    import switch_rewrite_metrics as metrics
    import switch_rewrite_preflight as prep
    from switch_trial import digest


class PromptIdentity(unittest.TestCase):
    def setUp(self):
        self.plan = samples.sample_plan(primary=320, extra=37)
        self.keys = list(self.plan["prompts"])
        self.case = json.loads((ROOT / "configs/switch_joint.json").read_bytes())
        self.cfg = self.case["baseline"]
        for arm in self.plan["arms"].values():
            arm["devices"] = self.case["hardware"]["devices"]
        self.profiles = dict(
            old=self.case, new=self.case, configs={name: self.cfg.copy() for name in prep.ROLES}
        )
        self.tokens = {}
        for side, arm in (("new", "new_native"), ("old", "old_best")):
            requests = {}
            for i, key in enumerate(self.keys):
                # Last 22 rows repeat earlier text while retaining distinct line IDs.
                j = i % 335
                prompt = self.plan["prompts"][key] = digest(["text", j])
                # The same sequence may decode differently in another tokenizer.
                ids = [0] * 31 + [j if side == "new" else 334 - j]
                requests[key] = dict(
                    input_tokens=len(ids), prompt_sha256=prompt, input_ids_sha256=digest(ids)
                )
            self.tokens[side] = dict(
                schema="switch-rewrite-tokenizer/v1",
                config_sha256=self.case["model"]["config_sha256"],
                max_position_embeddings=self.case["model"]["max_position_embeddings"],
                tokenizer_bundle_sha256=self.plan["arms"][arm]["tokenizer_sha256"],
                tokenizer_json_sha256=digest(["encoder", side]),
                vocab_size=4096,
                weights_verified=False,
                service_evidence=False,
                request_order_sha256=digest(self.keys),
                requests=requests,
            )

    def replay(self):
        # Recompute the frozen plan, receipt and Rank input hashes from the same
        # records. A stale digest must not be the reason an impossible map fails.
        p = prep._build(self.plan, self.profiles, self.tokens, None)
        plan, (main, tail) = traced_fixture(dict(self.plan, preflight=p))
        return metrics.verify_coverage(plan, main, tail)

    def test_repeated_rows_and_distinct_tokenizer_namespaces(self):
        self.assertEqual(len(set(self.plan["prompts"].values())), 335)
        first, other = self.keys[0], self.keys[334]
        self.assertNotEqual(self.plan["prompts"][first], self.plan["prompts"][other])
        self.assertEqual(
            self.tokens["new"]["requests"][first]["input_ids_sha256"],
            self.tokens["old"]["requests"][other]["input_ids_sha256"],
        )
        result = self.replay()
        self.assertTrue(result["rank_steps_checked"] and result["combined_output_consistent"])
        self.assertEqual(result["covered_requests"], 357)
        self.assertEqual([b["batch"] for b in result["batches"]], [1, 5, 8, 16])

    def test_tail_cannot_reuse_primary_ids_even_if_lengths_differ(self):
        tokens = self.tokens["new"]
        rows = tokens["requests"]
        main, tail = self.keys[0], self.keys[334]
        rows[tail]["input_ids_sha256"] = rows[main]["input_ids_sha256"]
        for length in (32, 33):
            with self.subTest(length=length), self.assertRaisesRegex(ValueError, "token|prompt"):
                rows[tail]["input_tokens"] = length
                capacity.inspect(self.plan, tokens, self.case, self.cfg)

    def test_empty_sequence_digest_cannot_claim_nonzero_length(self):
        tokens = self.tokens["old"]
        row = tokens["requests"][self.keys[334]]
        self.assertGreater(row["input_tokens"], 0)
        row["input_ids_sha256"] = digest([])
        with self.assertRaisesRegex(ValueError, "token|prompt"):
            capacity.inspect(self.plan, tokens, self.case, self.cfg)

    def test_consistently_rebuilt_rank_evidence_cannot_collapse_all_inputs(self):
        for row in self.tokens["new"]["requests"].values():
            row["input_ids_sha256"] = digest([0] * 32)
        with self.assertRaisesRegex(ValueError, "token|prompt"):
            self.replay()
