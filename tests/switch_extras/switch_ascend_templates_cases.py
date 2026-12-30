"""Two local template contracts, with no rendering or device on the metadata path."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_ascend_public_quality as public
    import switch_ascend_host as host
    from switch_trial import digest


class Templates(unittest.TestCase):
    def setUp(self):
        base = tempfile.TemporaryDirectory()
        self.addCleanup(base.cleanup)
        self.roots = {s: Path(base.name) / s for s in ("source", "target")}
        self.image = dict(versions={"vllm": "fixture"})
        for side, root in self.roots.items():
            root.mkdir()
            (root / "tokenizer_config.json").write_text(json.dumps(dict(chat_template=side)))
            (root / "chat_template.jinja").write_text(side)
            (root / "generation_config.json").write_text('{"eos_token_id":[248046,248044]}')

    def test_pins_match_runtime_digest_not_raw_file_hash(self):
        request = public.prepare({}, model_roots=self.roots, environment_sha256=digest(self.image))
        result = public.check_environment(request, self.roots, self.image)
        self.assertFalse(result["shared_template"] or result["quality_measured"])
        self.assertTrue(result["same_stop_ids"])
        self.assertEqual(
            request["arm_templates"],
            dict(
                old_best=digest("source"),
                new_native=digest("target"),
                new_optimized=digest("target"),
            ),
        )
        self.assertEqual(request["spec"]["template_sha256"], digest(request["arm_templates"]))

    def test_shared_contract_refused_before_any_launch(self):
        runtime = host.Runtime.__new__(host.Runtime)
        runtime.roots = self.roots
        runtime.image = self.image
        runtime.quality_request = public.prepare(
            {}, environment_sha256=digest(self.image), template_sha256=digest("target")
        )
        with patch.object(host.dispatch, "prepare", side_effect=self.fail):
            with self.assertRaisesRegex(ValueError, "shared template"):
                runtime.prepare()

    def test_changed_metadata_and_swapped_binding(self):
        req = public.prepare({}, model_roots=self.roots, environment_sha256=digest(self.image))
        new = self.roots["target"]
        (new / "chat_template.jinja").write_text("different")
        with self.assertRaisesRegex(ValueError, "conflicting"):
            public.check_environment(req, self.roots, self.image)
        (new / "tokenizer_config.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed model templates"):
            public.check_environment(req, self.roots, self.image)
        req["arm_templates"]["new_optimized"] = digest("different")
        req["spec"]["template_sha256"] = digest(req["arm_templates"])
        with self.assertRaisesRegex(ValueError, "arm template"):
            public.check_environment(req, self.roots, self.image)

    def test_invalid_or_duplicate_stops_and_templates(self):
        path = self.roots["source"]
        for raw in (
            '{"eos_token_id":true}',
            '{"eos_token_id":[1,1]}',
            '{"eos_token_id":1,"eos_token_id":2}',
        ):
            (path / "generation_config.json").write_text(raw)
            with self.assertRaises(ValueError):
                public.templates.inspect_model(path)
        (path / "generation_config.json").write_text('{"eos_token_id":0}')
        (path / "chat_template_other.jinja").write_text("unknown")
        with self.assertRaisesRegex(ValueError, "multiple"):
            public.templates.inspect_model(path)

    def test_no_template_only_allows_raw_protocol(self):
        arms = dict.fromkeys(public.large.ARMS, digest(None))
        spec = dict(template_sha256=digest(arms), datasets=dict(mmlu={}, humaneval={}))
        public._validate_templates(arms, spec)
        spec["datasets"]["gsm8k"] = {}
        with self.assertRaisesRegex(ValueError, "missing required"):
            public._validate_templates(arms, spec)


if __name__ == "__main__":
    unittest.main()
