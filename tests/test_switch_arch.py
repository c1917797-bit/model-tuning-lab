"""Fixture configs exercise component planning only, never benchmark evidence."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from switch_arch import build_architecture, inspect_config


class ArchitectureTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        self.source = folder / "base.json"
        self.target = folder / "config.json"
        self.base = dict(model_type="qwen3", hidden_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2,
                         _name_or_path="do-not-emit-in-reports")
        self.text = dict(self.base, model_type="qwen3_5_text",
                         layer_types=["linear_attention", "full_attention"],
                         linear_num_key_heads=4, linear_num_value_heads=8,
                         linear_key_head_dim=16, linear_value_head_dim=16,
                         linear_conv_kernel_dim=4, mtp_num_hidden_layers=1)
        self.hybrid = dict(model_type="qwen3_5", text_config=self.text, vision_config={})
        self.source.write_text(json.dumps(self.base), encoding="utf-8")
        self.target.write_text(json.dumps(self.hybrid), encoding="utf-8")
        dst = inspect_config(folder)
        nodes = dst["nodes"]
        self.catalog = dict(
            source_sha256=inspect_config(self.source)["sha256"], target_sha256=dst["sha256"],
            reviewed=True, evidence="review-fixture", cost_unit="hours",
            options={
                "old": dict(covers=["cache"], mode="reuse", cost=0),
                "state": dict(covers=["cache"], mode="adapt", cost=2),
                "remaining": dict(covers=[n for n in nodes if n != "cache"], mode="adapt", cost=3),
                "combined": dict(covers=nodes, mode="new", cost=7),
            },
            interactions=[["old", "remaining", 0], ["state", "remaining", 1]],
        )

    def result(self):
        return build_architecture(self.source, self.target, self.catalog)

    def test_config_only(self):
        result = self.result()
        self.assertIn("cache", result["changed"])
        self.assertEqual(result["excluded"], {"old": ["cache"]})
        self.assertEqual(result["graph"]["interactions"], [["state", "remaining", 1]])
        self.assertNotIn("old", result["graph"]["options"])
        self.assertEqual(result["target"]["features"]["linear_layers"], 1)
        self.assertTrue({"mtp", "vision", "linear_attention"} <= set(result["changed"]))
        self.assertNotIn("do-not-emit-in-reports", json.dumps(result))

    def test_exact_cover_with_interactions(self):
        try:
            import scipy.optimize
        except ImportError:
            self.skipTest("requires switch extra")
        if not hasattr(scipy.optimize, "milp"):
            self.skipTest("requires scipy with MILP")
        from switch_planner import cover
        self.assertEqual(cover(**self.result()["graph"])["cost"], 6)
        self.catalog["interactions"][-1][-1] = None
        self.assertEqual(cover(**self.result()["graph"])["selected"], ["combined"])

    def test_reject_stale_review_or_uncovered_nodes(self):
        for key, value in (("reviewed", False), ("reviewed", 1), ("evidence", " "),
                           ("target_sha256", "other"), ("source_sha256", "other")):
            before = self.catalog[key]
            self.catalog[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.result()
            self.catalog[key] = before
        self.catalog["options"].pop("combined")
        self.catalog["options"]["state"]["mode"] = "reuse"
        with self.assertRaisesRegex(ValueError, "cache"):
            self.result()

    def test_unknown_or_missing_configuration(self):
        for bad in (dict(self.base, model_type="qwen4"),
                    dict(self.base, num_attention_heads=True),
                    dict(self.base, num_experts=8),
                    dict(self.text, layer_types=["linear_attention"]),
                    dict(self.text, layer_types=["full_attention", "mystery"]),
                    dict(self.hybrid, text_config=self.base)):
            self.target.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                inspect_config(self.target)
        self.target.unlink()
        with self.assertRaises(ValueError):
            inspect_config(self.target)

    def test_invalid_costs_and_duplicate_pairs(self):
        for value in (True, -1, float("inf"), float("nan")):
            self.catalog["options"]["state"]["cost"] = value
            with self.assertRaises(ValueError):
                self.result()
        self.catalog["options"]["state"]["cost"] = 2
        self.catalog["interactions"].append(["remaining", "state", 3])
        with self.assertRaises(ValueError):
            self.result()

    def test_moe_quantization(self):
        obj = dict(self.base, model_type="qwen3_moe", num_experts=8, num_experts_per_tok=2,
                   quantization_config={"quant_method": "fixture"})
        self.target.write_text(json.dumps(obj), encoding="utf-8")
        result = inspect_config(self.target)
        self.assertEqual(result["features"]["num_experts"], 8)
        self.assertIn("quantization", result["nodes"])
