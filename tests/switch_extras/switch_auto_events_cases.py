"""Streaming CPU events, collector-clock checks and one actual tiny hybrid forward."""

import hashlib
import importlib.metadata
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_auto_cpu as cpu
    import switch_rewrite_capture as capture
    from switch_trial import digest


OPTIONS = dict(max_tokens=3, temperature=0, seed=0, ignore_eos=False)


def _deadline():
    return time.perf_counter_ns() + 60_000_000_000


def _collect(runner, texts, options, seqs):
    keys = tuple(digest(i) for i in range(len(texts)))
    hashes = {k: hashlib.sha256(s.encode("utf-8")).hexdigest() for k, s in zip(keys, texts)}
    encoding = dict(
        vocab_size=259,
        requests={
            k: dict(input_ids_sha256=digest(ids), input_tokens=len(ids))
            for k, ids in zip(keys, seqs)
        },
    )
    return capture._group(
        runner.events,
        texts,
        keys,
        hashes,
        dict(options, request_sha256=keys),
        60_000_000_000,
        encoding=encoding,
    )["requests"]


class Bytes:
    def __init__(self):
        self.encoded = []

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        self.encoded.append(text)
        return SimpleNamespace(ids=list(text.encode("utf-8")))

    def id_to_token(self, i):
        return chr(i) if i <= 256 else None

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens is False
        return bytes(ids).decode("utf-8")


class CPU:
    """Deterministic slot transitions. EOS at different steps, whitespace, and cap."""

    limit = 512

    def __init__(self):
        self.calls = []
        self.preflights = []

    def preflight(self, *args):
        self.preflights.append(args)

    def forward(self, ids, *, mask, cache, cached, optimized):
        self.calls.append((ids, [r[:] for r in mask], cache, cached, optimized))
        outputs = [[65, 256, 32, 97], [256, 88, 256, 98], [77, 78, 79, 99]]
        row = outputs[len(self.calls) - 1]
        return SimpleNamespace(argmax=lambda dim: SimpleNamespace(tolist=lambda: row)), len(
            self.calls
        )


class Live(unittest.TestCase):
    texts = ("u", "é", "ab", "u")

    def runner(self):
        r = cpu.Runner(CPU(), Bytes(), {256}, 0, "native")
        r.optimized = True
        return r

    def test_step_is_visible_before_decode_and_fixed_slots_survive_early_stop(self):
        r = self.runner()
        stream = r.events(self.texts, OPTIONS, _deadline())
        self.assertIs(iter(stream), stream)
        self.assertEqual(next(stream), dict(index=0, token_id=65))
        self.assertEqual(len(r.model.calls), 1)
        self.assertEqual(next(stream), dict(index=2, token_id=32))
        self.assertEqual(next(stream), dict(index=3, token_id=97))
        prefill = next(stream)
        self.assertEqual(prefill["finish"], "prefill")
        self.assertTrue(prefill["empty"])
        self.assertEqual(prefill["input_ids"], tuple("é".encode()))
        self.assertEqual(len(r.model.calls), 1)
        final = list(stream)
        self.assertEqual(
            [x.get("finish", x.get("token_id")) for x in final], [98, "stop", "stop", 99, "length"]
        )
        self.assertEqual(r.model.preflights, [(4, 2, 3)])
        self.assertEqual(r.model.calls[0][0][0], [0, 117])
        self.assertEqual(r.model.calls[0][1][0], [0, 1])
        self.assertEqual(r.model.calls[1][0], [[65], [0], [32], [97]])
        self.assertEqual(
            r.model.calls[2][1], [[0, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 0], [0, 1, 1, 1]]
        )
        self.assertEqual(
            [c[2:] for c in r.model.calls], [(None, True, True), (1, True, True), (2, True, True)]
        )
        self.assertEqual((r.prefills, r.decodes, r.generations), (1, 2, 4))
        self.assertEqual(r.encoder.encoded, list(self.texts))

    def test_collector_checks_actual_ids_and_matches_nonstreaming_api(self):
        rows = _collect(self.runner(), self.texts, OPTIONS, [list(s.encode()) for s in self.texts])
        replies = self.runner().generate(self.texts, 3)
        self.assertEqual([x["text"] for x in replies], ["A", "", " ", "abc"])
        self.assertEqual([r["finish"] for r in rows], ["stop", "prefill", "stop", "length"])
        for r, answer in zip(rows, replies):
            self.assertEqual(r["empty"], not answer["text"].strip())
            self.assertEqual(r["tokens"], answer["token_count"])
            self.assertEqual(r["answer_sha256"], digest(list(answer["text"].encode())))
            self.assertEqual(r["finish"] != "length", answer["stop"])
            self.assertGreater(answer["first_ns"], 0)
        self.assertIsNone(rows[1]["first_ns"])
        self.assertLess(rows[-1]["first_ns"], rows[-1]["last_ns"])
        with self.assertRaisesRegex(ValueError, "input IDs"):
            _collect(self.runner(), self.texts, OPTIONS, [[4], list("é".encode()), [97, 98], [117]])

    def test_contract_timeout_and_early_close(self):
        r = self.runner()
        for change in (
            dict(temperature=True),
            dict(seed=False),
            dict(ignore_eos=0),
            dict(max_tokens=0),
            dict(max_tokens=True),
            dict(top_k=5),
            dict(request_sha256=(digest(1),)),
        ):
            with self.assertRaises(ValueError):
                r.events(self.texts, dict(OPTIONS, **change), _deadline())
        with self.assertRaisesRegex(ValueError, "expired"):
            r.events(self.texts, OPTIONS, 1)
        self.assertFalse(r.model.calls)
        stream = r.events(self.texts, OPTIONS, _deadline())
        next(stream)
        with patch.object(cpu.time, "perf_counter_ns", return_value=2**63):
            with self.assertRaisesRegex(ValueError, "expired"):
                next(stream)
        self.assertEqual(len(r.model.calls), 1)
        self.assertEqual(r.generations, 0)
        r = self.runner()
        stream = r.events(self.texts, OPTIONS, _deadline())
        next(stream)
        stream.close()
        self.assertEqual((r.prefills, r.decodes, r.generations), (1, 0, 0))


class ActualCPU(unittest.TestCase):
    def test_binary_hybrid_with_real_logits_and_immediate_eos(self):
        with (
            patch.dict(
                os.environ,
                TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
            ),
            patch.object(sys, "path", [SCRIPTS, *sys.path]),
            tempfile.TemporaryDirectory() as work,
        ):
            try:
                if importlib.metadata.version("transformers") != "4.57.6":
                    self.skipTest("local tiny checkpoint helper requires Transformers 4.57.6")
                import torch
            except (importlib.metadata.PackageNotFoundError, ModuleNotFoundError):
                self.skipTest("missing local model dependencies")
            if torch.__version__ != "2.8.0+cpu":
                self.skipTest("local CPU test needs torch 2.8.0+cpu")
            import switch_pair_auto_cases as pair
            import switch_auto_stream
            from tokenizers import Tokenizer

            self.addCleanup(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(1)
            path = Path(work)
            pair.scripted(path, 1)
            model = switch_auto_stream.Model(path, cpu.checkpoint.inventory(path))
            encoder = Tokenizer.from_file(str(path / "tokenizer.json"))
            r = cpu.Runner(model, encoder, {encoder.token_to_id("<|im_end|>")}, 258, "stream")
            texts = ("a\n", "bA")
            rows = _collect(r, texts, OPTIONS, [r.ids(s) for s in texts])
            self.assertEqual([x["finish"] for x in rows], ["stop", "prefill"])
            self.assertEqual(rows[0]["answer_sha256"], digest(r.ids("A")))
            self.assertEqual((r.prefills, r.decodes, r.generations), (1, 1, 2))
