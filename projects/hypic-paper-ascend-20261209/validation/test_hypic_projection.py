"""CPU routing and bitwise controls for dev5. No vLLM imports, device or service.

Run with torch and either the wheel installed or monkeypatch/hypic-ascend on
PYTHONPATH. A row-wise RMSNorm and shape-dependent linear maps expose route errors.
"""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import torch

from hypic_ascend.core.batch import BatchHYPIC
from hypic_ascend.core.cache import CapsuleStore
from hypic_ascend.core.plan import segment_digest
from hypic_ascend.core.projection import ProjectionReuse
from hypic_ascend.core.worker import Request, WorkerHYPIC


NORM = "input_layernorm"
BA = "in_proj_ba"
QKVZ = "in_proj_qkvz"


class InputNorm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.residual = False

    @staticmethod
    def expected(x):
        scale = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + 1e-6)
        return (x.float() * scale).to(x.dtype)

    def forward(self, x):
        self.calls.append(x.clone())
        y = self.expected(x)
        return (y, x) if self.residual else y


class Linear(torch.nn.Module):
    """Both BA and QKVZ are shape sensitive. Never call forward for the oracle."""

    def __init__(self, offset):
        super().__init__()
        self.offset = offset
        self.calls = []

    def expected(self, x):
        return x + (len(x) % 97 + self.offset)

    def forward(self, x):
        self.calls.append(x.clone())
        return self.expected(x), None


class Votes:
    """Feed the worker's real TP agreement check four simulated rank replies."""

    def __init__(self):
        self.ballots = []
        self.reject = None

    def all_gather(self, value, dim):
        self.ballots.append(value.tolist())
        result = torch.cat([value] * 4, dim=dim)
        if self.reject is not None:
            rank, column = self.reject
            result[rank, column] ^= 1
        return result


class Worker:
    modern, native_decode_graphs = True, False
    layer_methods = WorkerHYPIC.layer_methods
    agree = WorkerHYPIC.agree
    rank, physical = 0, 2
    provenance = NS(producer_sha256="b" * 64)

    def __init__(self, directory, doc, split=False):
        self.torch = torch
        self.output = Path(directory)
        self.public = {segment_digest(doc)}
        self.group = Votes()
        self.capsules = CapsuleStore(4, 8 * 1024**2)
        self.warming = {}
        self.qualify = True
        names = ("in_proj_qkv", BA, "in_proj_z") if split else (QKVZ, BA)
        self.norm = InputNorm()
        self.layers = [NS(input_layernorm=self.norm)]
        self.projections = {name: Linear(i) for i, name in enumerate(names)}
        self.modules = {NORM: self.norm, **self.projections}
        self.gdn_layers = {0: NS(**self.projections)}
        self.fa_layers = {3: object()}
        self.batch = BatchHYPIC(self)
        self.projection = ProjectionReuse(self)

    def metadata(self):
        return self.meta

    def gdn_meta(self, index, meta):
        return meta

    def fa_meta(self, index, meta):
        return meta

    @property
    def records(self):
        path = self.output / "projection-0.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def sizes(self, name):
        return [len(x) for x in self.modules[name].calls]

    def run(self, *frames, mode="auto", speculative=False, mutate=False):
        # Frame order follows the native InputBatch, not the scheduler's dict.
        ids, positions, offsets, requests = [], [], [0], {}
        self.batch.known.clear()
        for i, (prompt, start, end) in enumerate(frames):
            key = f"req{i}"
            ids.extend(prompt[start:end])
            positions.extend(range(start, end))
            offsets.append(len(ids))
            self.batch.known[key] = Request(key, key, prompt, mode, 0, len(prompt), 0, end)
            requests[key] = NS(prompt_token_ids=prompt, num_computed_tokens=start)
        if mutate:
            ids[0] += 1
        n = len(ids)
        self.schedule = NS(num_scheduled_tokens={f"req{i}": offsets[i+1]-offsets[i]
                                                  for i in reversed(range(len(frames)))},
                           scheduled_encoder_inputs={}, scheduled_spec_decode_tokens={"req0": [1]}
                           if speculative else {})
        self.runner = NS(requests=requests, input_batch=NS(req_id_to_index=dict(zip(requests, range(len(frames))))),
                         device="cpu")
        self.meta = NS(num_actual_tokens=n, num_prefills=len(frames), num_decodes=0, num_decode_tokens=0,
                       num_spec_decodes=0, num_spec_decode_tokens=0, spec_sequence_masks=None,
                       query_start_loc=torch.tensor(offsets), seq_lens=torch.tensor([end for _, _, end in frames]))
        for module in self.modules.values():
            module.calls.clear()
        tokens = torch.tensor(ids)
        self.hidden = torch.stack((tokens % 109 + 1, tokens % 113 + 1), dim=1).to(torch.bfloat16)

        def native(count, *args):
            if count != n:
                raise AssertionError("a projection optimization changed the native model row count")
            normalized = self.norm(self.hidden)
            values = {name: proj(normalized)[0] for name, proj in self.projections.items()}
            return {NORM: normalized, **values}

        self.outputs = self.projection.forward(native, n, tokens, torch.tensor(positions), None, None)
        if any("forward" in vars(layer) for layer in self.modules.values()):
            raise AssertionError("leaked projection hook")

    def warm(self, doc, chunk):
        for start in range(0, len(doc), chunk):
            self.run((doc, start, min(start + chunk, len(doc))), mode="warm")


class TestProjection(unittest.TestCase):
    def make_worker(self, doc, split=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Worker(tmp.name, doc, split)

    def assert_native(self, worker):
        normalized = InputNorm.expected(worker.hidden)
        for name, module in worker.modules.items():
            expected = normalized if name == NORM else module.expected(normalized)
            self.assertTrue(torch.equal(worker.outputs[name].view(torch.uint8), expected.view(torch.uint8)), name)

    def test_full_document_intersects_three_physical_chunks(self):
        doc = tuple(range(16384))
        prompt = (19999,) * 3264 + doc + (20000,) * 13120
        w = self.make_worker(doc)
        w.warm(doc, 8064)
        self.assertEqual(w.records[0]["chunks"], 3)
        self.assertEqual(w.capsules.lookup(segment_digest(doc), doc).shapes, (8064, 8064, 256))
        for start in range(0, len(prompt), 8064):
            w.run((prompt, start, min(start + 8064, len(prompt))))
            self.assert_native(w)
        hits = w.records[1:]
        self.assertEqual([(h["logical_start"], h["logical_end"]) for h in hits],
                         [(3264, 8064), (8064, 16128), (16128, 19648)])
        self.assertEqual(sum(h["projection_rows_reused"] for h in hits), len(doc))
        self.assertEqual([h["wide_reuse"] for h in hits], [False, True, False])
        self.assertEqual([h["reused_modules"] for h in hits], [[NORM], [NORM, QKVZ, BA], [NORM]])
        self.assertTrue(all(h["exact"] and h["segment_sha256"] == segment_digest(doc) for h in hits))

    def test_only_norm_on_partial_or_different_projection_shape(self):
        doc = tuple(range(1024))
        prompt = (4000,) * 80 + doc + (5000,) * 48
        for split in (False, True):
            with self.subTest(split=split):
                w = self.make_worker(doc, split)
                w.warm(doc, len(doc))
                for start, end in ((0, len(prompt)), (80, 592)):
                    w.run((prompt, start, end))
                    self.assert_native(w)
                    self.assertEqual(w.records[-1]["reused_modules"], [NORM])
                    for name, module in w.projections.items():
                        self.assertEqual(w.sizes(name), [end-start])
                        self.assertTrue(torch.equal(module.calls[0], InputNorm.expected(w.hidden)))

    def test_no_padding_and_no_partial_ba_or_qkvz(self):
        doc = tuple(range(513))
        w = self.make_worker(doc)
        w.warm(doc, len(doc))
        self.assertEqual(w.sizes(BA), [513])
        self.assert_native(w)
        for cold in (128, 512, 513):
            prompt = (8000,) * 80 + doc + (9000,) * (cold - 80)
            w.run((prompt, 0, len(prompt)))
            self.assert_native(w)
            self.assertEqual(w.sizes(NORM), [cold, len(prompt)])
            for name in (BA, QKVZ):
                self.assertEqual(w.sizes(name), [len(prompt)])
            packed = w.norm.calls[0]
            self.assertTrue(torch.equal(packed, torch.cat([w.hidden[:80], w.hidden[80+len(doc):]])))

    def test_exact_tile_reuses_all_modules_without_recomputing_when_unverified(self):
        doc = tuple(range(512))
        prompt = (2000,) * 80 + doc + (2001,) * 48
        for split in (False, True):
            with self.subTest(split=split):
                w = self.make_worker(doc, split)
                w.warm(doc, len(doc))
                for verify in (True, False):
                    w.qualify = verify
                    w.run((prompt, 80, 592))
                    self.assert_native(w)
                    self.assertTrue(w.records[-1]["wide_reuse"])
                    self.assertEqual(w.records[-1]["reused_modules"], list(w.modules))
                    for name in w.modules:
                        self.assertEqual(w.sizes(name), [512] if verify else [])
                self.assertEqual(w.group.ballots[-1], w.group.ballots[-2])

    def test_norm_with_residual_is_rejected_and_hooks_are_restored(self):
        doc = tuple(range(512))
        w = self.make_worker(doc)
        w.norm.residual = True
        with self.assertRaisesRegex(RuntimeError, "RMSNorm without residual"):
            w.warm(doc, len(doc))
        self.assertFalse(w.capsules.entries)
        self.assertFalse(w.records)
        self.assertTrue(all("forward" not in vars(module) for module in w.modules.values()))

    def test_miss_mixed_speculative_and_bad_token_buffer_remain_native(self):
        doc = tuple(range(512))
        prompt = (2000,) + doc + (2001,)
        miss = prompt[:-2] + (2002, 2001)
        w = self.make_worker(doc)
        w.warm(doc, len(doc))
        valid, cold = (prompt, 0, len(prompt)), (miss, 0, len(miss))
        for frames, flags in [((cold,), {}), ((valid, cold), {}), ((valid,), {"speculative": True}),
                              ((valid,), {"mutate": True})]:
            w.run(*frames, **flags)
            self.assert_native(w)
            self.assertEqual(w.sizes(BA), [len(w.hidden)])
            self.assertEqual(len(w.records), 1)

    def test_same_tp_route_with_and_without_verification(self):
        doc = tuple(range(512))
        frames = [((2000,)*80 + doc + (2001,)*48, 0, 640), ((3000,)*112 + doc + (3001,)*64, 0, 688)]
        w = self.make_worker(doc)
        w.warm(doc, len(doc))
        routes = []
        for verify in (True, False):
            w.qualify = verify
            w.run(*frames)
            self.assert_native(w)
            self.assertEqual(w.sizes(NORM), [304, 1328] if verify else [304])
            self.assertEqual(w.sizes(BA), [1328])
            self.assertEqual(w.sizes(QKVZ), [1328])
            hits = w.records[-2:]
            self.assertEqual([h["packed_start"] for h in hits], [80, 752])
            self.assertTrue(all(h["verified"] == verify and h["exact"] is (True if verify else None)
                                for h in hits))
            routes.append((w.group.ballots[-1], [(h["request_id"], h["logical_start"], h["reused_modules"])
                                                 for h in hits]))
        self.assertEqual(routes[0], routes[1])

    def test_each_tp_rank_can_deny_or_disagree(self):
        doc = tuple(range(512))
        prompt = (2000,) + doc + (2001,)
        w = self.make_worker(doc)
        for rank in range(4):
            w.group.reject = (rank, 0)
            w.warm(doc, 512)
            self.assertFalse(w.capsules.entries)
        w.group.reject = None
        w.warm(doc, 512)
        for rank in range(4):
            for column in (0, 1):
                w.group.reject = (rank, column)
                w.run((prompt, 0, len(prompt)))
                self.assert_native(w)
                self.assertEqual(w.sizes(BA), [len(prompt)])
                self.assertEqual(len(w.records), 1)

    def test_corruption_is_detected_and_never_replaced_by_oracle(self):
        doc = tuple(range(512))
        prompt = (4000,) * 80 + doc + (5000,) * 48
        w = self.make_worker(doc)
        w.warm(doc, 512)
        entry = w.capsules.lookup(segment_digest(doc), doc)
        entry.values[BA][5, 1] = -20
        entry.values[QKVZ][7, 0] = -30
        # The partial frame must not read either corrupted projection.
        w.run((prompt, 0, len(prompt)))
        self.assert_native(w)
        self.assertTrue(w.records[-1]["exact"])
        w.run((prompt, 80, 592))
        hit = w.records[-1]
        self.assertFalse(hit["exact"])
        for name, row, column, value in ((BA, 5, 1, -20), (QKVZ, 7, 0, -30)):
            data = hit["modules"][name]
            self.assertEqual((data["differing_values"], data["first_row"], data["first_column"]),
                             (1, row, column))
            self.assertEqual(float(w.outputs[name][row, column]), value)
        entry.values[NORM][5, 1] = -40
        w.run((prompt, 0, len(prompt)))
        hit = w.records[-1]
        self.assertFalse(hit["exact"])
        self.assertEqual(hit["modules"][NORM]["first_row"], 85)
        self.assertEqual(float(w.outputs[NORM][85, 1]), -40)


if __name__ == "__main__":
    unittest.main()
