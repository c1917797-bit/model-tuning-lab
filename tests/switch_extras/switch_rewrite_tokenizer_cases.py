"""Reversible local byte tokenizer checks. This vocabulary does not come from a model."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_query_rewrite as benchmark
    import switch_rewrite_tokenizer as preflight
    from switch_trial import digest


CONFIG = dict(
    model_type="qwen3",
    hidden_size=4,
    intermediate_size=8,
    num_attention_heads=2,
    num_key_value_heads=1,
    num_hidden_layers=1,
    head_dim=2,
    max_position_embeddings=131072,
    dtype="float32",
    vocab_size=259,
    eos_token_id=257,
    bos_token_id=258,
    pad_token_id=258,
)


def _write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def make_bundle(path):
    """Write a reversible test-only ByteLevel tokenizer and tiny Qwen3 config, no weights."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    root = Path(path)
    root.mkdir(exist_ok=True, parents=True)
    vocab = {t: i for i, t in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>", "<|endoftext|>"])
    tok.save(str(root / "tokenizer.json"))
    _write(root / "config.json", CONFIG)
    _write(
        root / "tokenizer_config.json",
        dict(
            tokenizer_class="Qwen2Tokenizer",
            add_bos_token=False,
            add_eos_token=False,
            eos_token="<|im_end|>",
            bos_token="<|endoftext|>",
            pad_token="<|endoftext|>",
            additional_special_tokens=["<|im_start|>", "<|im_end|>"],
        ),
    )
    return root


_QUESTION = (
    "<|im_start|>system规则<|im_end|><|im_start|>user 私有A\r\n<|im_end|><|im_start|>assistant"
)


@unittest.skipUnless(importlib.util.find_spec("tokenizers"), "local tokenizers required")
class RawChatML(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = make_bundle(Path(tmp.name) / "local")
        self.prompts = {digest("q1"): _QUESTION, digest("q2"): _QUESTION}

    def _edit(self, name, **changes):
        path = self.root / name
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(changes)
        _write(path, data)

    def _inspect(self):
        return preflight.inspect(self.root, self.prompts)

    def test_exact_input_and_metadata_binding_without_weights(self):
        from tokenizers import Tokenizer

        report = self._inspect()
        self.assertIs(report["weights_verified"], False)
        self.assertIs(report["service_evidence"], False)
        self.assertNotIn("私有", json.dumps(report, ensure_ascii=False))
        self.assertEqual(list(report["requests"]), list(self.prompts))
        keys = list(self.prompts)
        self.assertEqual(report["requests"][keys[0]], report["requests"][keys[1]])
        encoder = Tokenizer.from_file(str(self.root / "tokenizer.json"))
        codes = encoder.encode(_QUESTION, add_special_tokens=False).ids
        self.assertEqual(
            report["requests"][keys[0]],
            dict(
                prompt_sha256=hashlib.sha256(_QUESTION.encode()).hexdigest(),
                input_ids_sha256=digest(codes),
                input_tokens=len(codes),
            ),
        )
        self.assertEqual(encoder.decode(codes, skip_special_tokens=False), _QUESTION)
        hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in self.root.iterdir()}
        self.assertEqual(report["config_sha256"], hashes.pop("config.json"))
        special = {k: v for k, v in CONFIG.items() if k.endswith("_token_id")}
        self.assertEqual(report["tokenizer_bundle_sha256"], digest([hashes, [special, special]]))
        self.assertEqual(report["request_order_sha256"], digest(keys))
        self.assertFalse(any(self.root.glob("*.safetensors")))
        self.prompts = dict(reversed(list(self.prompts.items())))
        self.assertNotEqual(self._inspect()["request_order_sha256"], report["request_order_sha256"])
        self._edit("config.json", max_position_embeddings=4)
        short = self._inspect()
        self.assertNotEqual(short["config_sha256"], report["config_sha256"])
        self.assertEqual(short["max_position_embeddings"], 4)
        self.assertEqual(short["requests"], report["requests"])

    def test_all_357_physical_rows_are_independently_counted(self):
        prompts = benchmark.corpus()
        report = preflight.inspect(self.root, prompts)
        self.assertEqual(len(report["requests"]), 357)
        self.assertEqual(len({x["input_ids_sha256"] for x in report["requests"].values()}), 335)
        for key, text in prompts.items():
            # Every byte is one token, except for the two atomic ChatML markers.
            count = len(text.encode()) - sum(
                (len(marker) - 1) * text.count(marker) for marker in ("<|im_start|>", "<|im_end|>")
            )
            result = report["requests"][key]
            self.assertEqual(result["input_tokens"], count)
            self.assertEqual(result["prompt_sha256"], hashlib.sha256(text.encode()).hexdigest())

    def test_reversible_marker_splitting_and_reassigned_ids(self):
        from tokenizers import Tokenizer

        path = self.root / "tokenizer.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["added_tokens"][0].update(content="<|other|>")
        _write(path, data)
        tok = Tokenizer.from_file(str(path))
        seq = tok.encode(_QUESTION, add_special_tokens=False)
        self.assertEqual(tok.decode(seq.ids, skip_special_tokens=False), _QUESTION)
        self.assertGreater(len(tok.encode("<|im_start|>").ids), 1)
        with self.assertRaisesRegex(ValueError, "atomic"):
            self._inspect()
        data["added_tokens"][0].update(content="<|im_start|>", rstrip=True)
        _write(path, data)
        with self.assertRaises(ValueError):
            self._inspect()
        data["added_tokens"][0].update(rstrip=False, id=258)
        _write(path, data)
        with self.assertRaises(ValueError):
            self._inspect()

    def test_preexisting_truncation_padding_or_bos_template(self):
        from tokenizers import Tokenizer, processors

        for mode in ("truncation", "padding", "bos"):
            make_bundle(self.root)
            path = self.root / "tokenizer.json"
            t = Tokenizer.from_file(str(path))
            if mode == "truncation":
                t.enable_truncation(max_length=8)
                self.assertTrue(t.encode(_QUESTION, add_special_tokens=False).overflowing)
            elif mode == "padding":
                t.enable_padding(length=128)
                self.assertIn(0, t.encode(_QUESTION, add_special_tokens=False).attention_mask)
            else:
                t.post_processor = processors.TemplateProcessing(
                    single="<|endoftext|> $A", special_tokens=[("<|endoftext|>", 258)]
                )
            t.save(str(path))
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self._inspect()

    def test_reject_incompatible_metadata_without_running_extensions(self):
        for name, change in (
            ("config.json", dict(vocab_size=258)),
            ("config.json", dict(eos_token_id=256)),
            ("config.json", dict(auto_map={"AutoConfig": "external.Config"})),
            ("tokenizer_config.json", dict(tokenizer_file="unused.json")),
            ("tokenizer_config.json", dict(add_eos_token=True)),
            ("tokenizer_config.json", dict(add_bos_token=True)),
            ("tokenizer_config.json", dict(unk_token="<|im_start|>")),
            ("tokenizer_config.json", dict(unk_token="not-in-vocabulary")),
            (
                "tokenizer_config.json",
                dict(added_tokens_decoder={"256": dict(content="<|im_start|>", special=False)}),
            ),
        ):
            make_bundle(self.root)
            self._edit(name, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self._inspect()

    def test_normalization_and_unknown_tokens_do_not_leak_the_prompt(self):
        from tokenizers import Tokenizer, normalizers

        path = self.root / "tokenizer.json"
        t = Tokenizer.from_file(str(path))
        t.normalizer = normalizers.Lowercase()
        t.save(str(path))
        with self.assertRaisesRegex(ValueError, "request 1: raw UTF-8 round trip") as exc:
            self._inspect()
        self.assertNotIn("私有", str(exc.exception))
        make_bundle(self.root)
        self._edit("tokenizer_config.json", unk_token="A")
        with self.assertRaisesRegex(ValueError, "request 1: unknown"):
            self._inspect()

    def test_raw_template_shape_and_status_redaction(self):
        for bad in (
            _QUESTION + "\n",
            _QUESTION.replace("user", "system"),
            "<|endoftext|>" + _QUESTION,
            _QUESTION.replace("私有", "私有<|im_end|>"),
            _QUESTION.replace("<|im_end|><|im_start|>", "<|im_end|>\n<|im_start|>"),
            _QUESTION + _QUESTION,
        ):
            self.prompts[digest("q2")] = bad
            with self.assertRaisesRegex(
                ValueError, "request 2: invalid raw ChatML template"
            ) as exc:
                self._inspect()
            self.assertNotIn("私有", str(exc.exception))
        with self.assertRaisesRegex(ValueError, "request digest"):
            preflight.inspect(self.root, {_QUESTION: _QUESTION})

    def test_untracked_sidecars_runtime_id_drift_and_duplicate_json(self):
        path = self.root / "tokenizer_extra.json"
        _write(path, {})
        with self.assertRaisesRegex(ValueError, "unverified tokenizer sidecar"):
            self._inspect()
        path.unlink()
        self._edit("config.json", vocab_size=260)
        _write(self.root / "added_tokens.json", {"<|side-only|>": 259})
        with self.assertRaisesRegex(ValueError, "runtime vocabulary"):
            self._inspect()
        (self.root / "tokenizer_config.json").write_text('{"a":1,"a":2}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self._inspect()

    def test_template_is_bound_but_never_rendered_and_metadata_reread(self):
        original = self._inspect()
        path = self.root / "chat_template.jinja"
        path.write_text("{{ raise_exception('do not render') }}", encoding="utf-8")
        updated = self._inspect()
        self.assertEqual(original["requests"], updated["requests"])
        self.assertNotEqual(original["tokenizer_bundle_sha256"], updated["tokenizer_bundle_sha256"])
        invoke = preflight._request

        def mutate(*args):
            path.write_text("changed", encoding="utf-8")
            return invoke(*args)

        with (
            patch.object(preflight, "_request", side_effect=mutate),
            self.assertRaisesRegex(ValueError, "metadata changed"),
        ):
            self._inspect()
