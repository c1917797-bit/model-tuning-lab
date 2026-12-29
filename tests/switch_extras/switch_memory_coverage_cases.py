"""Attribution of time-visible evidence in the generic transfer holdout."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import switch_memory_cases as fixtures

memory = fixtures.mem
STRUCTURE = dict(
    hidden_size=5120,
    num_hidden_layers=64,
    num_attention_heads=40,
    num_key_value_heads=8,
    linear_layers=48,
    full_layers=16,
    num_experts=0,
    mtp_layers=1,
)


class Coverage(unittest.TestCase):
    def setUp(self):
        self.f = fixtures.MemoryTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)

    def replay(self, cross=False):
        result = memory.holdout(self.f.root, cross_model_only=cross)
        self.assertEqual(sum(result["abstentions"].values()), result["abstained"])
        self.assertEqual(result["eligible"] + result["abstained"], sum(result["routes"].values()))
        for row in result["trials"]:
            self.assertEqual(
                row["earlier_samples"], len(row["train_ids"]) + sum(row["exclusions"].values())
            )
            self.assertEqual(row["abstention"] is None, "prior" in row["errors"])
        return result

    def test_veto_without_training_and_zero_eligible(self):
        bad = self.f.insert(1, 1.1, matched=False, decision="rejected")
        self.f.insert(2, 0.2)
        result = self.replay()
        (row,) = result["trials"]
        self.assertEqual(row["train_ids"], [])
        self.assertEqual(row["blocked_by"], [bad])
        self.assertEqual(row["exclusions"], {"veto_only": 1})
        self.assertEqual((row["route"], row["abstention"]), ("avoid", "negative_veto"))
        self.assertIsNone(result["mae"])

    def test_a_real_loss_can_train_and_veto_without_counting_twice(self):
        old = self.f.insert(1, -0.1)
        self.f.insert(2, 0.5)
        row = self.replay()["trials"][-1]
        self.assertEqual(row["train_ids"], [old])
        self.assertEqual(row["blocked_by"], [old])
        self.assertEqual(row["exclusions"], {})
        self.assertEqual(row["route"], "avoid")
        self.assertEqual(set(row["errors"]), {"prior", "nearest_gain", "default_gain"})
        self.assertIsNone(row["abstention"])

    def test_visibility_and_held_model_do_not_count_late_reviews(self):
        self.f.insert(1, 0.3, reviewed_on="2026-11-03")
        self.f.insert(2, 0.2)
        early = self.replay(True)["trials"]
        self.assertTrue(all(t["abstention"] == "no_earlier_samples" for t in early))
        self.f.insert(3, 0.2)
        late = self.replay(True)
        self.assertEqual(late["trials"][:2], early)
        self.assertEqual(late["target_models"], 1)
        self.assertEqual(late["trials"][-1]["exclusions"], {"held_model_archive": 1})
        self.assertEqual(late["trials"][-1]["abstention"], "only_held_model")

    def test_incompatible_inputs_and_correlated_options_reconcile(self):
        f = self.f
        f.query["structure"] = STRUCTURE
        source = f.insert(1, 0.4, target=dict(f.query, model="other"))
        f.insert(2, 0.3)
        rows = memory.inventory(f.root)
        options = rows[0]["samples"]

        def add(**kw):
            other = deepcopy(options[0])
            other["target"].update(kw)
            options.append(other)
            return other

        add(soc="another")
        add(structure=dict(STRUCTURE, mtp_layers=0))
        add(batch=32)
        del add()["target"]["structure"]
        add()["same_model_only"] = True
        add(structure=dict(STRUCTURE, linear_layers=16, full_layers=48))
        add(batch=5)
        with patch.object(memory, "inventory", return_value=rows):
            result = self.replay(True)
        last = result["trials"][-1]
        self.assertEqual(result["target_models"], 2)
        self.assertEqual(
            last["exclusions"],
            {
                k: 1
                for k in (
                    "scope_mismatch",
                    "incompatible_layout",
                    "outside_scale_range",
                    "missing_structure",
                    "same_model_only",
                    "linear_layer_share",
                    "correlated_alternative",
                )
            },
        )
        self.assertEqual(last["train_ids"], [source])
        self.assertEqual(result["eligible"], 1)
        self.assertIsNotNone(result["mae"])

    def test_no_source_hidden_as_a_numeric_failure(self):
        old = self.f.insert(1, 0.3)
        self.f.insert(2, 0.4)
        with patch.object(memory, "transfer", side_effect=ArithmeticError):
            last = self.replay()["trials"][-1]
        self.assertEqual(last["train_ids"], [old])
        self.assertEqual(last["abstention"], "unstable_fit")
        self.assertEqual(last["route"], "review")

    def test_duplicate_identity_is_not_an_independent_source(self):
        self.f.query["structure"] = STRUCTURE
        self.f.insert(1, 0.3, target=dict(self.f.query, model="previous"))
        self.f.insert(2, 0.4)
        rows = memory.inventory(self.f.root)
        rows[0]["samples"][0]["canonical_sha256"] = rows[1]["samples"][0]["evidence"]
        with patch.object(memory, "inventory", return_value=rows):
            last = self.replay(True)["trials"][-1]
        self.assertEqual(last["exclusions"], {"held_measurement": 1})
        self.assertEqual(last["abstention"], "no_compatible_prior")
        self.assertEqual(last["train_ids"], [])


if __name__ == "__main__":
    unittest.main()
