"""Pair intake is local inventory only. Recheck its pins against a separate catalog."""

import json
import sys
import unittest
from unittest.mock import patch

import switch_checkpoint_cases as tiny

with patch.object(sys, "path", [str(tiny.ROOT / "scripts"), *sys.path]):
    import switch_checkpoint as checkpoint
    from switch_pair_intake import intake


IDS = dict(source_id=("old", "v1"), target_id=("target", "v2"))


class PairIntake(unittest.TestCase):
    def setUp(self):
        self.f = tiny.CheckpointTests()
        self.addCleanup(self.f.doCleanups)
        self.f.setUp()

    def inspect(self, source, target, **kwargs):
        result = intake(source, target, **kwargs)
        for flag in ("device_requested", "deployment_permitted", "reviewed"):
            self.assertIs(result[flag], False)
        self.assertEqual(result["fixed_batch_benchmark"]["rows"], 357)
        return result

    def test_config_diff_has_no_checkpoint_identity(self):
        src, dst = self.f.src / "config.json", self.f.dst / "config.json"
        tiny.write(src, dict(json.loads(src.read_bytes()), mtp_num_hidden_layers=1))
        tiny.write(dst, dict(json.loads(dst.read_bytes()), intermediate_size=16))
        result = self.inspect(src, dst)
        self.assertEqual(result["identity_scope"], "config_only")
        self.assertEqual(result["action"], "need_checkpoints")
        self.assertIn("ffn", result["changed"])
        self.assertEqual(result["removed"], ["mtp"])
        self.assertIsNone(result.get("draft"))

    def test_unnamed_directories_cannot_create_a_draft(self):
        result = self.inspect(self.f.src, self.f.dst)
        self.assertEqual(result["identity_scope"], "local_inventory")
        self.assertIsNone(result.get("draft"))

    def bind(self):
        f = self.f
        result = self.inspect(f.src, f.dst, **IDS)
        self.assertEqual(result["identity_scope"], "local_inventory")
        draft = result["draft"]
        src, dst = checkpoint.inventory(f.src), checkpoint.inventory(f.dst)
        pair = dict(
            source=checkpoint.pin(src, *IDS["source_id"]),
            target=checkpoint.pin(dst, *IDS["target_id"]),
        )
        self.assertEqual(draft["case"]["checkpoints"], pair)
        model = draft["case"]["model"]
        self.assertEqual((model["name"], model["revision"]), IDS["target_id"])
        self.assertEqual(model["layer_types"], ["full_attention"])
        self.assertEqual(model["structure"], tiny.inspect_config(f.dst)["features"])
        for key in (
            "architecture",
            "config_sha256",
            "dtype",
            "weight_index_sha256",
            "parameter_count",
            "max_position_embeddings",
        ):
            self.assertEqual(model[key], dst[key])
        self.assertEqual(
            draft["catalog"],
            dict(
                checkpoints_sha256=tiny.digest(pair),
                source_sha256=src["config_sha256"],
                target_sha256=dst["config_sha256"],
            ),
        )
        # The independently supplied framework, options and review stay external.
        f.case["checkpoints"] = draft["case"]["checkpoints"]
        f.case["model"].update(model)
        f.catalog.update(draft["catalog"])

    def test_reviewed_catalog_must_still_recompute_tokenizers_and_weight_payloads(self):
        f = self.f
        self.bind()
        self.assertEqual(f.assess()["action"], "profile_and_tune")
        f.tokens(f.dst, 3)
        self.assertEqual(f.assess()["action"], "reject")
        self.bind()
        self.assertEqual(f.assess()["action"], "review_tokenizer")
        shard = f.dst / "model.safetensors"
        shard.write_bytes(shard.read_bytes()[:-1] + b"x")
        self.assertEqual(f.assess()["action"], "reject")

    def test_mixed_paths_or_incomplete_identity_fail_closed(self):
        f = self.f
        for a, b in ((f.src, f.dst / "config.json"), (f.src / "config.json", f.dst)):
            with self.subTest(directory=a.is_dir()), self.assertRaises(ValueError):
                intake(a, b)
        for key in IDS:
            for value in (None, ("", "v1"), ("model", "")):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    intake(f.src, f.dst, **{**IDS, key: value})

    def test_damaged_shard_cannot_fall_back_to_config_even_without_names(self):
        f = self.f
        shard = f.src / "model.safetensors"
        shard.write_bytes(shard.read_bytes()[:-1])
        for ids in ({}, IDS):
            with self.subTest(named=bool(ids)), self.assertRaises(ValueError):
                intake(f.src, f.dst, **ids)
