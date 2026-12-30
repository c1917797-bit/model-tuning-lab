"""Exercise generation blocks with local templates and a reversible byte vocabulary."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from jinja2 import TemplateSyntaxError
from switch_rewrite_tokenizer_cases import CONFIG, make_bundle

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_ascend_context_inputs as inputs
    from switch_trial import digest


class Generation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def renderer(self, text):
        return inputs._render(self.root, dict(chat_template=text), digest(text))

    def test_scoped_body_whitespace_and_literal_markers(self):
        render = self.renderer(
            "{% set x = 'outer' %}A  \n  {%- generation -%}\n"
            "{% set x = 'inner' %}{{ x }}  {{ messages[0].content }}  "
            "{%- endgeneration -%}\n  B{{ x }}{% raw %}{% generation %}{% endraw %}"
        )
        prompt = " 中文\n{{x}} "
        result = render([dict(content=prompt)], enable_thinking=False)
        self.assertEqual(result, "Ainner  " + prompt + "Bouter{% generation %}")

    def test_conditional_blocks_and_thinking(self):
        render = self.renderer(
            "{% for m in messages %}{% if m.role == 'assistant' %}"
            "{% generation %}[{{ m.content }}]{% endgeneration %}"
            "{% else %}{{ m.content }}{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}{% generation %}"
            "{% if enable_thinking %}<think>{% else %}<answer>{% endif %}"
            "{% endgeneration %}{% endif %}"
        )
        messages = [dict(role="user", content="Q"), dict(role="assistant", content="A")]
        self.assertEqual(render(messages, enable_thinking=True), "Q[A]<think>")
        self.assertEqual(render(messages, enable_thinking=False), "Q[A]<answer>")

    def test_unclosed_unmatched_and_unknown_tags_are_rejected(self):
        for text in ("{% generation %}x", "{% endgeneration %}", "{% unsupported %}"):
            with (
                self.subTest(text=text),
                self.assertRaises((TemplateSyntaxError, inputs.Unverified)),
            ):
                self.renderer(text)

    def test_template_imports_and_changed_local_file_remain_rejected(self):
        text = "{% generation %}{% include 'external.jinja' %}{% endgeneration %}"
        with self.assertRaisesRegex(inputs.Unverified, "unsupported_template_import"):
            self.renderer(text)
        (self.root / "chat_template.jinja").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed local chat template"):
            self.renderer("{% generation %}x{% endgeneration %}")

    def test_measure_preserves_exact_input_ids_and_decode(self):
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(make_bundle(self.root) / "tokenizer.json"))
        render = self.renderer("Q:{% generation %}{{ messages[0].content }}{% endgeneration %}\nA:")

        def encode(text):
            return tok.encode(text, add_special_tokens=False).ids

        prompt = "一加一？\r\n 2 "
        expected = "Q:" + prompt + "A:"
        result = inputs._measure(
            "gsm8k",
            [prompt],
            inputs.public._generation(False),
            (encode, render, tok, {}),
            CONFIG["vocab_size"],
        )
        self.assertTrue(result["roundtrip_exact"] and result["prompt_preserved"])
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["lengths"], [len(expected.encode())])
        self.assertEqual(
            result["rendered_sha256"], digest([inputs.public.quality.text_pin(expected)])
        )
        self.assertEqual(result["input_ids_sha256"], digest([digest(encode(expected))]))
