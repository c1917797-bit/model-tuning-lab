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

    def layered(self):
        self.setup_shared(258)
        self.edit("tokenizer_config.json", eos_token="<|im_end|>", bos_token=None)
        self.edit(
            "generation_config.json",
            bos_token_id=258,
            pad_token_id=258,
            eos_token_id=[257, 258],
            do_sample=True,
        )

    @staticmethod
    def audio(start):
        names = (
            "<|audio_start|>",
            "<|audio_end|>",
            "<tts_pad>",
            "<tts_text_bos>",
            "<tts_text_eod>",
            "<tts_text_bos_single>",
            "<|audio_pad|>",
        )
        return {
            str(i): dict(
                content=word,
                lstrip=False,
                normalized=False,
                rstrip=False,
                single_word=False,
                special=True,
            )
            for i, word in enumerate(names, start)
        }

    def test_tail_ids_must_not_be_relocated_into_a_small_vocabulary(self):
        self.layered()
        for start in (259, 248070):
            self.edit("tokenizer_config.json", added_tokens_decoder=self.audio(start))
            with self.assertRaises(ValueError):
                tokens.inspect(self.root, self.one)

    def test_declared_audio_tail_matches_native_tokens_and_keeps_source_bytes(self):
        from tokenizers import Tokenizer

        self.layered()
        rows = self.audio(259)
        self.edit("tokenizer_config.json", added_tokens_decoder=rows)
        before = tokens.checkpoint._read(self.root)[1]
        # Scale the frozen offset only for the tiny byte vocabulary. Test the
        # actual offset and rejection of relocated records separately.
        self.assertEqual(tokens._AUDIO_FIRST, 248070)
        with patch.object(tokens, "_AUDIO_FIRST", 259):
            info = tokens.inspect(self.root, self.one)
            encoder = tokens.encoder(self.root)
        self.assertIsInstance(encoder, Tokenizer)
        self.assertEqual(tokens.checkpoint._read(self.root)[1], before)
        for key, text in self.one.items():
            seq = encoder.encode(text, add_special_tokens=False).ids
            self.assertEqual(info["requests"][key]["input_ids_sha256"], digest(seq))
        for key, row in rows.items():
            self.assertEqual(
                encoder.encode(row["content"], add_special_tokens=False).ids, [int(key)]
            )
            token = encoder.get_added_tokens_decoder()[int(key)]
            self.assertEqual({k: getattr(token, k) for k in row}, row)
        encoder.save(str(self.root / "tokenizer.json"))
        full = tokens.inspect(self.root, self.one)
        self.assertEqual(full["requests"], info["requests"])
        self.assertNotEqual(full["tokenizer_bundle_sha256"], info["tokenizer_bundle_sha256"])
        self.assertEqual(tokens.encoder(self.root).get_vocab(), encoder.get_vocab())

    def test_added_tail_must_be_exact_complete_and_not_chatml(self):
        self.layered()
        for fault in (
            "gap",
            "collision",
            "impersonate",
            "not_special",
            "strip",
            "unknown",
            "missing",
        ):
            rows = self.audio(259)
            if fault == "gap":
                rows["266"] = rows.pop("262")
            elif fault == "collision":
                rows["259"]["content"] = "<|im_end|>"
            elif fault == "impersonate":
                rows["259"]["content"] = "<|im_start|>assistant"
            elif fault == "not_special":
                rows["259"]["special"] = 1
            elif fault == "strip":
                rows["259"]["rstrip"] = True
            elif fault == "unknown":
                rows["259"]["extra"] = True
            else:
                del rows["259"]["normalized"]
            self.edit("tokenizer_config.json", added_tokens_decoder=rows)
            with self.subTest(fault=fault), patch.object(tokens, "_AUDIO_FIRST", 259):
                with self.assertRaises(ValueError):
                    tokens.encoder(self.root)
        self.edit("tokenizer_config.json", added_tokens_decoder=self.audio(259))
        wrong = tiny._QUESTION.replace("user", "user<|audio_start|>")
        with (
            patch.object(tokens, "_AUDIO_FIRST", 259),
            self.assertRaisesRegex(ValueError, "request 1"),
        ):
            tokens.inspect(self.root, {digest(1): wrong})

    def test_layered_text_chat_and_generation_roles(self):
        original = tiny.preflight.inspect(self.root, self.one)
        self.layered()
        files, hashes = tokens.checkpoint._read(self.root)
        text = files["config.json"]["text_config"]
        _, ids = tokens.checkpoint._tokenizer(files, text, text["vocab_size"])
        self.assertEqual((ids[257], ids[258]), ("<|im_end|>", "<|endoftext|>"))
        row = tokens.inspect(self.root, self.one)
        self.assertEqual(row["requests"], original["requests"])
        contract = row["stop_contract"]
        self.assertEqual(contract["stop_ids"], [257, 258])
        self.assertEqual(contract["shared_bos_eos_id"], 258)
        self.assertEqual(contract["im_end_id"], 257)
        self.assertFalse(contract["automatic_special_tokens"])
        self.assertEqual(contract["generation_config_sha256"], hashes["generation_config.json"])
        self.assertEqual(tokens.checkpoint._read(self.root)[1], hashes)
        self.edit("generation_config.json", do_sample=False)
        other = tokens.inspect(self.root, self.one)
        self.assertNotEqual(row["tokenizer_bundle_sha256"], other["tokenizer_bundle_sha256"])

    def test_layered_eos_never_relaxes_other_roles_or_other_models(self):
        for file, changes in (
            ("generation_config.json", dict(bos_token_id=None)),
            ("generation_config.json", dict(pad_token_id=257)),
            ("generation_config.json", dict(eos_token_id=[257])),
            ("generation_config.json", dict(eos_token_id=[258, 257, 257])),
            ("generation_config.json", dict(eos_token_id=[258, 257, 256])),
            ("generation_config.json", dict(ignore_eos=True)),
            ("generation_config.json", dict(forced_eos_token_id=257)),
            ("tokenizer_config.json", dict(eos_token_id=258)),
            ("tokenizer_config.json", dict(pad_token=None)),
            ("tokenizer_config.json", dict(add_special_tokens=True)),
            ("config.json", dict(eos_token_id=257)),
            ("config.json", dict(model_type="qwen3")),
            ("special_tokens_map.json", dict(eos_token="<|endoftext|>")),
        ):
            tiny.make_bundle(self.root)
            self.layered()
            self.edit(file, **changes)
            files, _ = tokens.checkpoint._read(self.root)
            text = files["config.json"]["text_config"]
            with self.subTest(file=file, changes=changes):
                with self.assertRaises(ValueError):
                    tokens.checkpoint._tokenizer(files, text, text["vocab_size"])
                with self.assertRaises(ValueError):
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
