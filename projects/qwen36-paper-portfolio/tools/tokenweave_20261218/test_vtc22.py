"""CPU contracts for VTC22. No model or NPU dependencies."""
from types import SimpleNamespace as NS
from textwrap import indent
import unittest
from unittest.mock import patch

import torch

import vtc22 as v


SRC = """
class AscendGatedDeltaNetAttention:
    def forward(self):
        pass
    def _forward_core(self, meta, core_attn_out, core_attn_out_spec, core_attn_out_non_spec):
        self.updates += 1
        spec_sequence_masks = meta.spec_sequence_masks
        spec_token_indx = meta.spec_token_indx
        non_spec_token_indx = meta.non_spec_token_indx
        num_actual_tokens = meta.num_actual_tokens
        if spec_sequence_masks is not None and core_attn_out_non_spec is not None:
""" + indent(v.MERGE, "            ") + """
        elif spec_sequence_masks is not None:
            core_attn_out[:num_actual_tokens] = core_attn_out_spec.squeeze(0)
        else:
            core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)
        self.commits += 1
        return core_attn_out
"""


def metadata(a=(0, 1), b=(2, 3, 4, 5), dt=torch.int64):
    return NS(num_prefills=1, num_spec_decodes=1, num_decodes=0,
              spec_sequence_masks=torch.tensor([True, False]),
              spec_token_indx=torch.tensor(a, dtype=dt), non_spec_token_indx=torch.tensor(b, dtype=dt),
              num_actual_tokens=6, num_spec_decode_tokens=len(a), num_prefill_tokens=len(b))


def tensors(dt=torch.bfloat16):
    x = torch.arange(24, dtype=dt).reshape(1, 6, 2, 2)
    return torch.full((8, 2, 2), -33, dtype=dt), x[:, :2], x[:, 2:]


def frame():
    return dict(scheduled=6, readbacks=0)


class Tests(unittest.TestCase):
    def setUp(self):
        scope = {"torch": torch}
        exec(SRC, scope)
        self.donor = scope["AscendGatedDeltaNetAttention"]
        self.patched = v.compile_core(SRC, "fixture.py", scope)
        self.obj = NS(updates=0, commits=0)
        self.builder = NS(num_spec=1)

    def test_ast_fail_closed(self):
        for changed in (SRC.replace("merged_out.squeeze(0)", "merged_out.squeeze(1)"),
                        SRC.replace(" is not None", " is None"),
                        SRC.replace("merged_out.index_copy_", "merged_out.index_add_")):
            with self.assertRaises(RuntimeError):
                v.compile_core(changed, "fixture.py", {"torch": torch})

    def test_both_orders_and_padding(self):
        for a,b in (((0,1), (2,3,4,5)), ((4,5), (0,1,2,3))):
            for verify in (True, False):
                # CPU index_copy_ requires long indices. Check int32-only
                # plan construction separately without modifying the oracle.
                for inference in (True, False):
                    with torch.inference_mode(inference):
                        m = metadata(a, b)
                    info = v.proof(torch, self.builder, m, frame())
                    move = v.Merge(torch, info, verify)
                    out, x, y = tensors()
                    out[-1].fill_(float("nan"))
                    ref = out.clone()
                    self.donor._forward_core(self.obj, m, ref, x, y)
                    self.patched(self.obj, m, out, x, y, _vtc22=move)
                    self.assertTrue(move.direct)
                    self.assertTrue(torch.equal(out.view(torch.int16), ref.view(torch.int16)))
                    self.assertEqual(bool(move.flags), verify)
        self.assertEqual(self.obj.updates, 16)
        self.assertEqual(self.obj.commits, 16)

    def test_no_assumption_from_lengths_or_flags(self):
        self.assertIsNotNone(v.proof(torch, self.builder, metadata(dt=torch.int32), frame()))
        for m in (metadata((0,2), (1,3,4,5)), metadata((1,0)), metadata((0,0)),
                  metadata((0,1), (1,2,3,4)), metadata((5,6)), metadata((0,1), (2,3,4))):
            self.assertIsNone(v.proof(torch, self.builder, m, frame()))
        m = metadata()
        f = frame()
        self.assertIsNotNone(v.proof(torch, self.builder, m, f))
        self.assertIsNone(v.proof(torch, self.builder, m, f))
        self.assertEqual(f["readbacks"], 1)

    def test_native_fallbacks(self):
        for mode in ("alias", "dtype", "stale", "stride", "inplace"):
            m = metadata()
            move = v.Merge(torch, v.proof(torch, self.builder, m, frame()), True)
            out, x, y = tensors(torch.float32 if mode == "dtype" else torch.bfloat16)
            if mode == "alias":
                # Source lies inside the destination. The unmodified temporary
                # is required before either write to the real destination.
                y = out[:4].unsqueeze(0)
            if mode == "stale":
                m.spec_token_indx = m.spec_token_indx.clone()
            if mode == "inplace":
                m.spec_token_indx.copy_(torch.tensor([1, 0]))
            if mode == "stride":
                out = out.transpose(1,2)
            ref = out.clone()
            self.donor._forward_core(self.obj, m, ref, x, y)
            self.patched(self.obj, m, out, x, y, _vtc22=move)
            self.assertFalse(move.direct)
            self.assertTrue(torch.equal(out, ref))

    def test_oracle_catches_padding_and_nonfinite(self):
        m = metadata()
        move = v.Merge(torch, v.proof(torch, self.builder, m, frame()), True)
        for row in (0, 7):
            out, _, _ = tensors()
            ref = out.clone()
            out.view(torch.int16)[row, 0, 1] ^= 1
            move.compare(out, ref)
            self.assertFalse(bool(move.flags))
        out[0].fill_(float("inf"))
        move.compare(out, out.clone())
        self.assertFalse(bool(move.flags))

    def bind(self, verify=True, stale=False, raise_once=False):
        donor = self.donor
        class Target:
            _forward_core = donor._forward_core
            forward = donor.forward
        class Builder:
            num_spec = 1
            def build(self):
                return metadata()
        layers = {}
        for i in v.LAYERS:
            obj = Target()
            obj.prefix = f"model.layers.{i}.gdn"
            obj.updates = obj.commits = 0
            layers[obj.prefix] = obj
        ctx = NS(no_compile_layers=layers)
        trace = []
        def execute(scheduler):
            m = Builder().build()
            ctx.attn_metadata = {k: (metadata() if stale else m) for k in layers}
            for obj in layers.values():
                obj._forward_core(m, *tensors())
            return 57
        def emit(event, **fields):
            trace.append((event,fields))
        def broken(obj, *args, **kw):
            obj.updates += 1
            raise ValueError("state advanced")
        runner = NS(execute_model=execute)
        with patch.object(torch, "npu", NS(is_current_stream_capturing=lambda:False), create=True):
            v.bind(torch, runner, layers, donor, Target, Builder, lambda:ctx,
                   broken if raise_once else self.patched, emit, verify)
            scheduler = NS(num_scheduled_tokens={"draft":2,"context":4},
                           scheduled_spec_decode_tokens={"draft":[3]})
            if raise_once:
                with self.assertRaisesRegex(ValueError,"state advanced"):
                    runner.execute_model(scheduler)
                self.assertEqual(sum(m.updates for m in layers.values()),1)
                self.assertEqual(trace[-1][0], "failure")
                return
            self.assertEqual(runner.execute_model(scheduler), 57)
            scheduler.scheduled_spec_decode_tokens = {}
            self.assertEqual(runner.execute_model(scheduler), 57)
            self.assertTrue(all(m.updates == m.commits == 2 for m in layers.values()))
            self.assertEqual(len(trace),1)
            rec = trace[0][1]
            self.assertEqual(rec["calls"], list(v.LAYERS))
            self.assertEqual(rec["hits"], [] if stale else list(v.LAYERS))
            self.assertEqual(rec["checked"], 48 if verify and not stale else 0)
            self.assertFalse(rec["failed"])
            self.assertEqual(rec["readbacks"], 1)

    def test_48_live_receivers(self):
        self.bind()

    def test_no_per_layer_host_copy_in_measure(self):
        calls = []
        actual = torch.Tensor.cpu
        def cpu(value):
            calls.append(value.numel())
            return actual(value)
        with patch.object(torch.Tensor,"cpu",cpu), patch.object(torch.Tensor,"item",side_effect=AssertionError):
            self.bind(verify=False)
        self.assertEqual(calls, [6])

    def test_wrong_metadata_never_writes_directly(self):
        self.bind(stale=True)

    def test_no_retry_after_state_update(self):
        self.bind(raise_once=True)


if __name__ == "__main__":
    unittest.main()
