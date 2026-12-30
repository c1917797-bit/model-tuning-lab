"""Short constructor, receipt and intake counterexamples. No device or model inference."""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_ascend_onboard_cases as onboard

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_ascend_aux_review as review
    from switch_trial import digest, script_id

source = review.source


class AuxiliaryReview(unittest.TestCase):
    def setUp(self):
        pair = onboard.Onboard()
        pair.setUp()
        self.addCleanup(pair.doCleanups)
        self.pair = pair
        self.image = {"input": "test image"}
        self.root = next(iter(pair.roots.values())).parent
        tables = {}
        for side, root in pair.roots.items():
            info = pair.infos[root]
            tables[side] = {}
            for role in review.ROLES:
                table = {role + ".weight": [[11, 7], "BF16"]}
                tables[side][role] = table
                info["auxiliary"][role] = dict(
                    declared=True,
                    profile=review.auxiliary.PROFILES[role],
                    status="shape_match",
                    tensors=1,
                    expected_tensors=1,
                    differences={},
                    layout_sha256=digest(table),
                    prefix=review.auxiliary.PREFIXES[role][0],
                )
        self.export = dict(
            schema="switch-ascend-aux-source/v1",
            method="transformers_meta_and_vllm_declarations",
            image_sha256=digest(self.image),
            sources=deepcopy(source.PINS),
            contract=dict(unit="meta"),
            layouts=tables,
            weights_read=False,
            device_requested=False,
            service_evidence=False,
            reviewed=False,
            script_sha256=script_id("switch_ascend_aux_source.py"),
        )
        self.collect = pair.start(source, "collect", return_value=self.export)
        self.inspect = pair.start(
            source, "_source", return_value=(None, self.image, {"qwen3_5_mtp.py": b"test"})
        )
        pair.start(source, "_mtp_contract", return_value=self.export["contract"])

    def make(self):
        draft = self.pair.run_pair(rootfs=self.root)
        obj = draft["auxiliary_reference"]
        self.args = dict(
            source_dir=self.pair.roots["source"],
            target_dir=self.pair.roots["target"],
            rootfs=self.root,
            draft=draft,
            manifests=obj["manifests"],
            packet=obj["packet"],
        )
        return draft

    def approved(self):
        return dict(
            schema=review.DECISION,
            reviewer_sha256=digest("unit reviewer"),
            packet_sha256=digest(self.args["packet"]),
            decisions={s: {k: "approve" for k in review.ROLES} for s in review.SIDES},
        )

    def bind(self, decision):
        raw = json.dumps(decision, sort_keys=True).encode()
        return review.bind(**self.args, review=raw, expected_review_sha256=sha256(raw).hexdigest())

    def test_both_pins_single_scan_no_self_approval(self):
        draft = self.make()
        before = deepcopy(draft)
        self.assertEqual(self.pair.inventory.call_count, 2)
        self.collect.assert_called_once()
        data = draft["auxiliary_reference"]
        self.assertEqual(data["packet_sha256"], digest(data["packet"]))
        self.assertFalse(data["packet"]["reviewed"])
        self.assertNotIn("auxiliary_layouts", draft["catalog"])
        self.assertIn("independent_layout_references", draft["pending"])
        catalog = self.bind(self.approved())
        self.assertFalse(catalog["reviewed"])
        self.assertNotIn("target_references", catalog)
        self.assertEqual(draft, before)
        self.assertFalse(review.auxiliary.gaps(data["manifests"], catalog["auxiliary_layouts"]))
        swapped = deepcopy(catalog["auxiliary_layouts"])
        swapped["source"] = swapped["target"]
        with self.assertRaisesRegex(ValueError, "invalid source"):
            review.auxiliary.gaps(data["manifests"], swapped)
        self.pair.engine.assert_not_called()

    def test_missing_approval_changed_receipt_and_different_job_block(self):
        self.make()
        with self.assertRaisesRegex(ValueError, "approved review bytes"):
            review.bind(**self.args, review=b"{}", expected_review_sha256=digest("wrong"))
        decision = self.approved()
        decision["decisions"]["target"]["vision"] = "abstain"
        with self.assertRaisesRegex(ValueError, "all four"):
            self.bind(decision)
        prior = self.approved()
        self.args["packet"]["action"] = "approved"
        with self.assertRaisesRegex(ValueError, "all four"):
            self.bind(prior)
        with self.assertRaisesRegex(ValueError, "stale"):
            self.bind(self.approved())

    def test_stale_config_or_manifest_and_image_rejected(self):
        self.make()
        approval = self.approved()
        self.image["input"] = "changed"
        with self.assertRaisesRegex(ValueError, "stale"):
            self.bind(approval)
        self.image["input"] = "test image"
        self.args["manifests"]["target"]["parameter_count"] += 1
        with self.assertRaisesRegex(ValueError, "different checkpoint"):
            self.bind(approval)
        self.args["manifests"]["target"]["parameter_count"] -= 1
        path = self.pair.roots["source"] / "config.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "different checkpoint"):
            self.bind(approval)

    def test_wrong_type_or_transpose_cannot_pass_even_after_rehash(self):
        for role, value in (("vision", [[7, 11], "BF16"]), ("mtp", [[11, 7], "F16"])):
            with self.subTest(role=role):
                with patch.dict(self.export["layouts"]["target"][role], {role + ".weight": value}):
                    with self.assertRaisesRegex(ValueError, "independent reference mismatch"):
                        self.make()
        self.export["sources"]["qwen3_5.py"] = digest("unrelated")
        with self.assertRaisesRegex(ValueError, "unverified implementation export"):
            self.make()


class SourceChecks(unittest.TestCase):
    def test_backend_guard_before_import(self):
        with patch.dict(os.environ, {"TORCH_DEVICE_BACKEND_AUTOLOAD": "1"}):
            with self.assertRaisesRegex(ValueError, "isolated offline CPU"):
                source._runtime(Path.cwd())

    def test_source_pins_reject_modified_declaration(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            data = root / "transformers/models/qwen3_5"
            data.mkdir(parents=True)
            (data / "configuration_qwen3_5.py").write_text("raise AssertionError()")
            with (
                patch.object(source.engine, "audit_image", return_value={}),
                patch.object(source.engine.inventory, "paths", return_value=(root, {})),
            ):
                with self.assertRaisesRegex(ValueError, "different auxiliary model source"):
                    source._source(root)

    def test_projection_attention_and_loader_are_checked_without_import(self):
        predictor = """class Qwen3_5MultiTokenPredictor:
    def __init__(self):
        self.fc = ColumnParallelLinear(self.config.hidden_size * 2, self.config.hidden_size, bias=False, gather_output=True)
        self.layers = torch.nn.ModuleList(Qwen3_5DecoderLayer(layer_type='full_attention') for i in range(self.num_mtp_layers))
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(config.hidden_size)
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(config.hidden_size)
        self.norm = Qwen3_5RMSNorm(config.hidden_size)

class Qwen3_5MTP:
    def load_weights(self):
        return ['mtp.', 'model.', 'embed_tokens', 'lm_head']
raise AssertionError()
"""
        self.assertEqual(source._mtp_contract(predictor)["fc_multiplier"], 2)
        for before, after in [
            ("* 2", "* 3"),
            ("full_attention", "linear_attention"),
            ("embed_tokens", "local"),
            ("bias=False", "bias=True"),
        ]:
            with self.subTest(change=after), self.assertRaises(ValueError):
                source._mtp_contract(predictor.replace(before, after))
