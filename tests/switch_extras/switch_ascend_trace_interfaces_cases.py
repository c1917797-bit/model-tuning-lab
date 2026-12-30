"""Only tiny source fixtures with independent test pins. Never import or execute image files."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from switch_ascend_engine_cases import _fixture, inv

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import switch_ascend_trace_interfaces as interfaces
    import switch_ascend_trace_host as host
    from switch_trial import digest


MODEL = b"""raise RuntimeError("never import")
@MULTIMODAL_REGISTRY.register_processor(object)
class Qwen3_5ForConditionalGeneration:
    def forward(self,input_ids,positions,intermediate_tensors=None,inputs_embeds=None,**kwargs):
        pass
class Qwen3_5DecoderLayer(Qwen3NextDecoderLayer):
    pass
"""
GRAPH = b"""raise RuntimeError("never import")
class Qwen3NextDecoderLayer:
    def forward(self,hidden_states,residual,positions):
        pass
"""
RELEASE = "0.30.0"


def _ticket(configuration=False):
    # Static inputs only. No pretend measurements, claims of activation or independent reviews.
    case = json.loads((ROOT / "configs/switch_joint.json").read_bytes())
    catalog = json.loads((ROOT / "configs/switch_qwen36_qwen38.json").read_bytes())
    ids = [1, 2, 3]
    target = dict(weights_sha256=digest("small target"))
    case.update(
        checkpoints=dict(source=dict(weights_sha256=digest("small source")), target=target),
        state_probe=dict(
            input_sha256=digest(ids),
            weights_sha256=target["weights_sha256"],
            prompt_tokens=3,
            decode_steps=2,
            repeats=2,
            vocab_size=16,
        ),
    )
    catalog["checkpoints_sha256"] = digest(case["checkpoints"])
    layout = (["linear_attention"] * 3 + ["full_attention"]) * 16
    if configuration:
        catalog["options"]["verify-runtime"].update(kind="configuration")
    selected = []
    for name in ("reuse-unchanged", "reuse-kv", "verify-runtime"):
        option = catalog["options"][name]
        route = option.get("kind", "interface") if option["mode"] == "adapt" else "reuse"
        selected.append(dict(name=name, covers=option["covers"], mode=option["mode"], route=route))
    result = dict(
        source_sha256=catalog["source_sha256"],
        target_sha256=catalog["target_sha256"],
        checkpoints=dict(pair_sha256=digest(case["checkpoints"])),
        selected=selected,
        removed=[],
        catalog_sha256=interfaces.arch._digest(catalog),
    )
    work = interfaces.adaptation.request(case, result, catalog, layout=layout)
    return dict(
        schema=interfaces.state.SCHEMA,
        phase="quote",
        expected_runtime_sha256=None,
        action="review_integration",
        required_scope="service",
        case=case,
        catalog=catalog,
        prompt_ids=ids,
        state_probe=case["state_probe"],
        integration_request=work,
        request_sha256=digest(work),
        device_requested=False,
        service_evidence=False,
        deployment_permitted=False,
    )


class Interfaces(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.dest = self.root / "private"
        self.image = self.root / "rootfs"
        _, self.paths = _fixture(self.image, RELEASE)
        self.models = self.image / "vllm-workspace/vllm/vllm/model_executor/models"
        self.models.mkdir(parents=True)
        self.model = self.models / "qwen3_5.py"
        self.graph = self.models / "qwen3_next.py"
        self.model.write_bytes(MODEL)
        self.graph.write_bytes(GRAPH)
        (self.models / "unused.py").write_text("raise RuntimeError")
        registry = self.root / "image.json"
        registry.write_text(json.dumps({RELEASE: inv.inspect_image(self.image)}))
        without_real_registry = patch.object(interfaces.engine, "REGISTRY", registry)
        without_real_registry.start()
        self.addCleanup(without_real_registry.stop)
        self.ticket = _ticket()

    def pins(self):
        table = interfaces.upstream._ASCEND_FORWARDS
        return patch.dict(
            table,
            {
                name: (file, sha256((self.models / file).read_bytes()).hexdigest(), symbol, keys)
                for name, (file, _, symbol, keys) in table.items()
            },
        )

    def prepare(self, **kw):
        return interfaces.prepare(
            self.image, self.dest, self.ticket, ticket_sha256=digest(self.ticket), **kw
        )

    def test_exact_specs_only_no_class_or_filename_whitelist(self):
        upstream = interfaces.upstream
        records = upstream.ascend_specs()
        self.assertTrue(upstream.recognized(upstream.spec("model")))
        for spec in records.values():
            self.assertTrue(upstream.recognized(spec))
            for changes in (
                dict(file="copy.py"),
                dict(source_sha256=digest("other")),
                dict(positional=2),
                dict(positional=True),
                dict(keywords=[]),
                dict(symbol="Unrelated.forward"),
            ):
                self.assertFalse(upstream.recognized(dict(spec, **changes)))
        with self.assertRaisesRegex(ValueError, "changed framework source"):
            self.prepare()
        self.assertFalse(self.dest.exists())

    def test_decorated_model_and_inherited_decoder_staged_as_private_inputs(self):
        before = digest(self.ticket)
        with self.pins():
            report = self.prepare()
            bindings = host._bindings(self.dest, self.ticket)
        self.assertEqual(digest(self.ticket), before)
        self.assertEqual(
            sorted(p.name for p in self.dest.iterdir()),
            ["bindings.json", "qwen3_5.py", "qwen3_next.py"],
        )
        self.assertEqual((self.dest / self.model.name).read_bytes(), MODEL)
        self.assertEqual((self.dest / self.graph.name).read_bytes(), GRAPH)
        self.assertEqual(bindings["active"], ["reuse-kv", "reuse-unchanged", "verify-runtime"])
        by_role = bindings["checks"]["verify-runtime"]["interfaces"]
        self.assertEqual(by_role["model"]["keywords"], ["input_ids", "positions"])
        self.assertEqual(by_role["graph"]["keywords"], ["hidden_states", "residual", "positions"])
        self.assertEqual(report["binding_sha256"], host._binding_pin(bindings))
        self.assertFalse(
            report["device_requested"]
            or report["service_evidence"]
            or report["deployment_permitted"]
        )
        self.assertEqual(self.model.read_bytes(), MODEL)
        with self.assertRaisesRegex(ValueError, "fresh private"):
            self.prepare()

    def test_no_interface_sources_for_configuration_only(self):
        self.ticket = _ticket(configuration=True)
        self.assertEqual(self.prepare()["files"], [])
        settings = host._bindings(self.dest, self.ticket)["checks"]["verify-runtime"]
        self.assertEqual(settings["settings"], self.ticket["case"]["baseline"])
        self.assertEqual([p.name for p in self.dest.iterdir()], ["bindings.json"])

    def test_edited_or_unrecognized_calls_fail_before_publishing(self):
        with self.pins():
            self.graph.write_bytes(GRAPH + b"# changed")
            with self.assertRaisesRegex(ValueError, "changed framework source"):
                self.prepare()
        self.assertFalse(self.dest.exists())
        self.graph.write_bytes(GRAPH.replace(b"residual", b"unmatched"))
        with self.pins(), self.assertRaises(TypeError):
            self.prepare()
        self.assertFalse(self.dest.exists())
        self.graph.write_bytes(GRAPH)
        self.model.write_bytes(MODEL + b"Qwen3_5ForConditionalGeneration.forward = replacement\n")
        with self.pins(), self.assertRaisesRegex(ValueError, "reassigned interface"):
            self.prepare()
        self.assertFalse(self.dest.exists())

    def test_image_version_or_engine_source_mismatch_fails_before_publication(self):
        with self.pins():
            with self.assertRaisesRegex(ValueError, "release"):
                self.prepare(release="0.23.0")
            self.paths["engine"].write_bytes(self.paths["engine"].read_bytes() + b"# changed")
            with self.assertRaisesRegex(ValueError, "unreviewed image"):
                self.prepare()
        self.assertFalse(self.dest.exists())

    def test_ticket_phase_and_framework_must_match_image(self):
        self.ticket["phase"] = "screen"
        with self.assertRaisesRegex(ValueError, "changed state phase"):
            self.prepare()
        self.ticket["phase"] = "quote"
        case = self.ticket["case"]
        case["model"]["framework"] = "vllm=0.23.0|vllm_ascend=0.23.0|cann=9.1.0"
        self.ticket["integration_request"]["case_sha256"] = digest(case)
        self.ticket["request_sha256"] = digest(self.ticket["integration_request"])
        with self.assertRaisesRegex(ValueError, "versions disagree"):
            self.prepare()
        self.assertFalse(self.dest.exists())

    def test_reject_stale_ticket_wrong_role_and_unsafe_destination(self):
        before = digest(self.ticket)
        self.ticket["phase"] = "screen"
        with self.assertRaisesRegex(ValueError, "pinned"):
            interfaces.prepare(self.image, self.dest, self.ticket, ticket_sha256=before)
        self.ticket["phase"] = "quote"
        original = deepcopy(self.ticket)
        work = self.ticket["integration_request"]
        work["selected"][-1] = dict(work["selected"][-1], route="configuration")
        self.ticket["request_sha256"] = digest(work)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            self.prepare()
        self.ticket = original
        self.dest = self.models / "unsafe"
        with self.assertRaisesRegex(ValueError, "fresh private"):
            self.prepare()
        self.assertFalse(self.dest.exists())
        self.dest = self.root / "existing"
        self.dest.mkdir()
        (self.dest / "bindings.json").write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "fresh private"):
            self.prepare()
        self.assertEqual((self.dest / "bindings.json").read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
