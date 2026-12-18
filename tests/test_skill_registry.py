"""Offline contract checks. Never start a service or read device state."""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    from check_skill_registry import validate
finally:
    sys.path.pop(0)


class RegistryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.skill = self.root / ".agents/skills/example/SKILL.md"
        self.skill.parent.mkdir(parents=True)
        self.skill.write_text("---\nname: example\ndescription: Check evidence\n---\n", encoding="utf-8")
        self.registry = self.root / ".agents/skills.registry.yaml"
        self.entry = """  - id: example
    path: .agents/skills/example
    purpose: Check benchmark evidence
    status: experimental
    triggers: [核对证据]
    scope: [tests/**]
"""
        self.write(self.entry)

    def write(self, entry):
        self.registry.write_text("schema: mst/v1\nskills:\n" + entry, encoding="utf-8")

    def test_valid(self):
        self.assertEqual(validate(self.root), 1)

    def test_duplicate_id(self):
        self.write(self.entry * 2)
        with self.assertRaisesRegex(ValueError, "duplicate skill id"):
            validate(self.root)

    def test_duplicate_mapping_key(self):
        self.write(self.entry + "    status: stable\n")
        with self.assertRaisesRegex(ValueError, "duplicate YAML key"):
            validate(self.root)

    def test_invalid_routing(self):
        for before, after, error in [
            ("skills/example", "skills/elsewhere", "path"),
            ("experimental", "unknown", "status"),
            ("Check benchmark evidence", "Generated from repository-transformation-v0.1.", "purpose"),
            ("[核对证据]", "[]", "triggers"),
            ("[tests/**]", "[' ']", "scope"),
        ]:
            with self.subTest(field=error), self.assertRaisesRegex(ValueError, error):
                self.write(self.entry.replace(before, after))
                validate(self.root)

    def test_body_cannot_supply_frontmatter(self):
        self.skill.write_text("---\nname: example\n---\ndescription: hidden\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "frontmatter"):
            validate(self.root)

    def test_wrong_name(self):
        self.skill.write_text("---\nname: other\ndescription: Example\n---\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "frontmatter"):
            validate(self.root)

    def test_missing_file(self):
        self.skill.unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            validate(self.root)

    def test_unregistered_file(self):
        extra = self.skill.parent.parent / "other/SKILL.md"
        extra.parent.mkdir()
        extra.touch()
        with self.assertRaisesRegex(ValueError, "unregistered skills: other"):
            validate(self.root)


class RepositoryTest(unittest.TestCase):
    def test_live_registry(self):
        self.assertGreater(validate(ROOT), 0)

    def test_mode_contract(self):
        quality = ROOT / ".agents/skills/ascend-model-quality-evaluation"
        guide = (quality / "SKILL.md").read_text(encoding="utf-8")
        contract = (quality / "references/quality-test-contract.md").read_text(encoding="utf-8")
        blocks = re.findall(r"```json\n(.*?)\n```", contract, re.S)
        profiles = [json.loads(block) for block in blocks]
        self.assertEqual(len(profiles), 2)
        for profile, mode, limit in zip(profiles, (False, True), (1024, 2048)):
            self.assertIs(profile["enable_thinking"], mode)
            self.assertEqual(profile["max_output_tokens"], limit)
            self.assertIs(profile["ignore_eos"], False)
            self.assertEqual(profile["repetitions_per_arm_and_dataset"], 3)
            self.assertIn(f"`enable_thinking={str(mode).lower()}`, `max_output_tokens={limit}`", guide)
        shared = {k: v for k, v in profiles[0].items() if k not in ("enable_thinking", "max_output_tokens")}
        self.assertEqual(profiles[1], dict(shared, enable_thinking=True, max_output_tokens=2048))
