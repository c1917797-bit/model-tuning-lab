"""Use the physical corpus with a local synthetic byte vocabulary, never release weights."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_large_layout_cases as layouts
import switch_rewrite_tokenizer_cases as tiny

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_large_tokens as tokens
    import switch_rewrite_dataset as dataset
    from switch_trial import digest


@unittest.skipUnless(importlib.util.find_spec("tokenizers"), "local tokenizer dependency")
class LargeTokens(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = tiny.make_bundle(Path(work.name))
        self.one = {digest("sample"): tiny._QUESTION}

    def edit(self, file, **changes):
        path = self.root / file
        data = json.loads(path.read_bytes()) if path.exists() else {}
        tiny._write(path, dict(data, **changes))

    def setup_shared(self, shared):
        config = layouts.fixture()
        config["text_config"].update(bos_token_id=shared, eos_token_id=shared)
        name = "<|im_end|>" if shared == 257 else "<|endoftext|>"
        tiny._write(self.root / "config.json", config)
        self.edit("tokenizer_config.json", bos_token=name, eos_token=name)
        self.edit("generation_config.json", eos_token_id=257 if shared == 257 else [258, 257])

    def test_existing_distinct_bos_eos_result_is_unchanged(self):
        self.assertEqual(
            tokens.inspect(self.root, self.one), tiny.preflight.inspect(self.root, self.one)
        )

    def test_all_physical_rows_and_both_declared_stop_layouts_preserve_bytes(self):
        corpus = dataset.corpus()
        key = next(iter(corpus))
        sample = {key: corpus[key]}
        original = tiny.preflight.inspect(self.root, sample)
        for shared, expected in ((257, [257]), (258, [258, 257])):
            prompts = sample if shared == 257 else corpus
            self.setup_shared(shared)
            with self.assertRaises(ValueError):
                tiny.preflight.inspect(self.root, self.one)
            _, hashes = tokens.checkpoint._read(self.root)
            result = tokens.inspect(self.root, prompts)
            self.assertEqual(tokens.checkpoint._read(self.root)[1], hashes)
            self.assertEqual(result["config_sha256"], hashes.pop("config.json"))
            special = [{}, dict(bos_token_id=shared, eos_token_id=shared)]
            self.assertEqual(result["tokenizer_bundle_sha256"], digest([hashes, special]))
            self.assertEqual(result["requests"][key], original["requests"][key])
            self.assertEqual(len(result["requests"]), 1 if shared == 257 else 357)
            self.assertEqual(result["request_order_sha256"], digest(list(prompts)))
            contract = result["stop_contract"]
            self.assertEqual(contract["im_start_id"], 256)
            self.assertEqual(contract["im_end_id"], 257)
            self.assertEqual(contract["shared_bos_eos_id"], shared)
            self.assertEqual(contract["stop_ids"], expected)
            self.assertEqual(contract["generation_config_sha256"], hashes["generation_config.json"])
            self.assertIs(contract["automatic_special_tokens"], False)
            self.assertFalse(result["service_evidence"] or result["weights_verified"])

    def test_missing_stop_unknown_extra_duplicate_or_forced_generation(self):
        self.setup_shared(258)
        (self.root / "generation_config.json").unlink()
        with self.assertRaisesRegex(ValueError, "generation"):
            tokens.inspect(self.root, self.one)
        for eos in (
            258,
            257,
            None,
            [257, 258, 256],
            [257, 258, 0],
            [258, 257, 257],
            [258, True],
            [258, 248320],
        ):
            self.edit("generation_config.json", eos_token_id=eos)
            with self.subTest(eos=eos), self.assertRaises(ValueError):
                tokens.inspect(self.root, self.one)
        self.edit("generation_config.json", eos_token_id=[257, 258], forced_bos_token_id=258)
        with self.assertRaises(ValueError):
            tokens.inspect(self.root, self.one)

    def test_checkpoint_rejection_must_not_be_reinterpreted_as_additional_stop(self):
        self.setup_shared(258)
        self.edit("tokenizer_config.json", eos_token="<|im_end|>")
        with self.assertRaisesRegex(ValueError, "inconsistent eos id"):
            tokens.inspect(self.root, self.one)

    def test_conflicting_special_tokens_template_and_marker_positions(self):
        for change in (
            dict(bos_token_id=257),
            dict(bos_token="<|im_start|>"),
            dict(unk_token="<|im_end|>"),
            dict(pad_token_id=256),
            dict(image_token_id=257),
            dict(video_token_id=248320),
            dict(eos_token_ids=[256, 257]),
            dict(add_bos_token=True),
            dict(add_eos_token=True),
        ):
            tiny.make_bundle(self.root)
            self.setup_shared(258)
            self.edit("tokenizer_config.json", **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                tokens.inspect(self.root, self.one)
        tiny.make_bundle(self.root)
        self.setup_shared(257)
        for extra in ("<|im_end|>", "<|endoftext|>"):
            wrong = tiny._QUESTION.replace("user", "user" + extra)
            with self.assertRaisesRegex(ValueError, "request 1"):
                tokens.inspect(self.root, {digest(1): wrong})

    def test_reject_bos_postprocessor_and_metadata_drift(self):
        from tokenizers import Tokenizer, processors

        self.setup_shared(257)
        file = self.root / "tokenizer.json"
        encoder = Tokenizer.from_file(str(file))
        encoder.post_processor = processors.TemplateProcessing(
            single="<|im_end|> $A", special_tokens=[("<|im_end|>", 257)]
        )
        encoder.save(str(file))
        with self.assertRaises(ValueError):
            tokens.inspect(self.root, self.one)
        tiny.make_bundle(self.root)
        self.setup_shared(257)
        request = tokens.native._request

        def mutate(*args):
            self.edit("generation_config.json", eos_token_id=[257])
            return request(*args)

        with (
            patch.object(tokens.native, "_request", mutate),
            self.assertRaisesRegex(ValueError, "changed"),
        ):
            tokens.inspect(self.root, self.one)
