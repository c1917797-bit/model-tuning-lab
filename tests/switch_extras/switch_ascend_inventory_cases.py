"""Verify runtime source identity without importing a vLLM image or touching a device."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from switch_ascend_engine_cases import _fixture, inv, runner


RELEASE = "0.30.0"
FILES = {
    "v1_core": "v1/engine/core.py",
    "v1_scheduler": "v1/core/sched/scheduler.py",
    "v1_scheduler_output": "v1/core/sched/output.py",
    "v1_output_processor": "v1/engine/output_processor.py",
    "cache": "config/cache.py",
    "compilation": "config/compilation.py",
    "vllm_config": "config/vllm.py",
}


class RuntimeSources(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def test_additional_pins_are_specific_to_the_reviewed_v1_release(self):
        registry = json.loads(runner.REGISTRY.read_bytes())
        old = registry["0.23.0"]["sources"]
        current = registry[RELEASE]["sources"]
        self.assertEqual(len(old), 9)
        self.assertEqual(current.keys(), old.keys() | FILES.keys())
        self.assertEqual(len(set(current.values())), 16)
        self.assertEqual(current["v1_core"], runner.pipeline.CORE)
        for key in FILES:
            self.assertRegex(current[key], "^[0-9a-f]{64}$")
        self.assertEqual(inv.runtime_paths(self.root, "0.23.0"), {})
        core = self.root / "vllm-workspace/vllm/vllm"
        self.assertEqual(
            inv.runtime_paths(self.root, RELEASE), {k: core / v for k, v in FILES.items()}
        )

    def test_stale_nine_file_inventory_cannot_admit_a_new_image(self):
        with patch.object(inv, "runtime_paths", return_value={}):
            _fixture(self.root, RELEASE)
        with self.assertRaisesRegex(ValueError, "invalid runtime source"):
            inv.inspect_image(self.root)

    def test_each_runtime_file_is_checked_independently_before_launch(self):
        _fixture(self.root, RELEASE)
        paths = inv.runtime_paths(self.root, RELEASE)
        for key, file in paths.items():
            # Include Python 3.12 syntax and an import sentinel. The source pin
            # must work on a reader that cannot parse or execute these modules.
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(f"raise RuntimeError('{key}')\r\ntype T = int\r\n".encode())
        image = inv.inspect_image(self.root)
        registry = self.root / "fixture-registry.json"
        registry.write_text(json.dumps({RELEASE: image}), encoding="utf-8")
        with patch.object(runner, "REGISTRY", registry):
            self.assertEqual(runner.audit_image(self.root, RELEASE), image)
            for key, file in paths.items():
                with self.subTest(source=key):
                    raw = file.read_bytes()
                    self.assertEqual(image["sources"][key], sha256(raw).hexdigest())
                    file.write_bytes(raw.replace(b"\r\n", b"\n"))
                    changed = inv.inspect_image(self.root)
                    self.assertEqual(changed["signatures"], image["signatures"])
                    self.assertEqual(changed["worker_pins"], image["worker_pins"])
                    self.assertEqual(
                        {k for k, v in changed["sources"].items() if v != image["sources"][k]},
                        {key},
                    )
                    with self.assertRaisesRegex(ValueError, "unreviewed"):
                        runner.audit_image(self.root, RELEASE)
                    file.write_bytes(raw)
