"""Input diagnostics cannot run a model or authorize scoring."""

import hashlib
import json
from unittest.mock import patch
import unittest

import switch_ascend_context_cases as fx


class Survey(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fx.Context.setUpClass()
        cls.addClassCleanup(fx.Context.doClassCleanups)
        import switch_ascend_input_survey as survey

        cls.survey = survey
        cls.paths = fx.Context.paths
        cls.roots = fx.Context.roots

    def test_exact_input_widths_even_without_a_judge(self):
        pins = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in self.paths.items()}
        count = len(json.loads(self.paths["longbenchv2"].read_bytes()))
        with (
            patch.dict(self.survey.screens.PINS, pins),
            patch.dict(self.survey.screens.COUNTS, longbenchv2=count),
            patch.object(fx.ev, "score", side_effect=AssertionError),
        ):
            data = self.survey.inspect(self.roots, self.paths)
        self.assertFalse(data["quality_measured"] or data["device_requested"])
        self.assertNotIn("AssertionError", json.dumps(data))
        self.assertNotIn("6 times 7", json.dumps(data))
        self.assertNotIn(str(fx.Context.root), json.dumps(data))
        a, b = [data["models"][key]["datasets"] for key in ("source", "target")]
        self.assertEqual(a["humaneval"]["count"], 164)
        self.assertEqual(a["humaneval"], b["humaneval"])
        self.assertEqual(b["longbenchv2"]["count"], count)
        self.assertNotEqual(a["gsm8k"]["input_blocks_sha256"], b["gsm8k"]["input_blocks_sha256"])
        self.assertEqual(a["gsm8k"]["required_context"], b["gsm8k"]["max_input_tokens"] + 6 + 1024)
        self.assertFalse(b["gsm8k"]["errors"])

    def test_bad_rows_identified_across_chunks_without_dumping_prompts(self):
        def render(messages, **kwargs):
            return messages[0]["content"].strip()

        samples = ["OK"] * 127 + [" question with spaces ", "OK", " leading space"]
        with (
            patch.object(self.survey, "_prompts", return_value=samples),
            patch.object(self.survey.inputs, "_render", return_value=render),
        ):
            data = self.survey.inspect(self.roots, {"gsm8k": self.paths["gsm8k"]})
        for model in data["models"].values():
            row = model["datasets"]["gsm8k"]
            self.assertEqual(row["error_rows"], {"prompt_changed": [128, 130]})
        self.assertNotIn("question with spaces", json.dumps(data))

    def test_streamed_array_handles_chunk_boundary_and_checks_trailing_data(self):
        p = fx.Context.root / "chunked.json"
        raw = [dict(context="题" * (1 << 20)), dict(context="ok")]
        p.write_bytes(json.dumps(raw, ensure_ascii=False).encode())

        def stream():
            return list(self.survey._longbench(p, hashlib.sha256(p.read_bytes()).hexdigest(), 2))

        self.assertEqual(stream(), raw)
        with self.assertRaisesRegex(ValueError, "different LongBench"):
            list(self.survey._longbench(p, "0" * 64, 2))
        p.write_bytes(b"[{},{}]" + b" " * (2 << 20) + b"[]")
        with self.assertRaisesRegex(ValueError, "trailing LongBench"):
            stream()
        for bad in [b"[{},{}] {}", b"[{},{} ,{}]", b'[{"a":1,"a":2},{}]', b"[{},"]:
            p.write_bytes(bad)
            with self.assertRaises(ValueError):
                stream()
