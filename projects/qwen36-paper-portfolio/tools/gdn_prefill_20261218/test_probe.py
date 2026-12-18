"""Run with python -B test_probe.py. NumPy simulates strides, never an NPU result."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import gdn_prefill_probe as probe


class Tensor:
    device = SimpleNamespace(type="npu")

    def __init__(self, value):
        self.data = np.asarray(value)
        self.shape = self.data.shape
        self.ndim = self.data.ndim
        self.dtype = self.data.dtype

    def stride(self, index=None):
        if index is None:
            return tuple(s // self.data.itemsize for s in self.data.strides)
        return self.data.strides[index] // self.data.itemsize

    def transpose(self, a, b):
        return Tensor(self.data.swapaxes(a, b))

    def contiguous(self):
        return Tensor(np.ascontiguousarray(self.data))

    def is_contiguous(self):
        return self.data.flags.c_contiguous

    def to(self, dtype):
        return Tensor(self.data.astype(dtype, copy=False))

    def view(self, dtype):
        return self.data.view(dtype)


# NumPy fp16 is a 16-bit layout proxy, no BF16 accuracy claim.
T = SimpleNamespace(bfloat16=np.float16, float32=np.float32,
                    int32=np.int32, int16=np.int16, stack=np.stack,
                    isfinite=lambda x: np.isfinite(x.data))


def norm(x):
    a = x.data.astype("f4")
    return Tensor((a / np.sqrt((a*a).sum(-1, keepdims=True) + 1e-6)).astype(x.dtype))


def arguments(rows=11, padding=0):
    rng = np.random.default_rng(42)
    slab = rng.normal(size=(8, rows + padding, 128)).astype("f2")
    q, k, v = [Tensor(x[None, :, :rows, :].swapaxes(1, 2)) for x in np.split(slab, [2, 4], 0)]
    g = Tensor(rng.normal(size=(1, rows, 4)).astype("f4"))
    b = Tensor(rng.normal(size=(1, rows, 4)).astype("f2"))
    state = Tensor(rng.normal(size=(2, 4, 128, 128)).astype("f4"))
    meta = SimpleNamespace(keep_meta=None, cu_seqlens_host=[0, rows // 2, rows],
                           chunk_indices_chunk64_host=[(0, 0), (1, 0)])
    return q, k, v, g, b, state, meta


class LayoutTest(unittest.TestCase):
    def test_head_first(self):
        for rows, pad in [(11, 0), (64, 0), (127, 1), (1026, 14)]:
            with self.subTest(rows=rows, pad=pad):
                q,k,v,g,b,state,meta = arguments(rows, pad)
                self.assertIsNone(probe.bypass_reason(T,q,k,v,g,b,state,meta))
                initial = state.data.copy()

                def kernel(qh, kh, vh, gates, betas, **kw):
                    for raw, actual in ((q,qh), (k,kh)):
                        expected = norm(raw.contiguous()).data.swapaxes(1, 2)
                        self.assertTrue(np.array_equal(expected.view("i2"), actual.data.view("i2")))
                    self.assertTrue(np.array_equal(v.data.swapaxes(1, 2), vh.data))
                    self.assertEqual(pad == 0, np.shares_memory(vh.data, v.data))
                    self.assertTrue(np.array_equal(g.data, gates.data))
                    self.assertTrue(np.array_equal(b.data, betas.data))
                    self.assertEqual(kw["layout"], "BNSD")
                    self.assertFalse(kw["state_v_first"])
                    self.assertFalse(kw["use_qk_l2norm_in_kernel"])
                    self.assertTrue(kw["disable_recompute"])
                    self.assertEqual(kw["chunk_size"], 64)
                    self.assertIs(kw["cu_seqlens"], meta.cu_seqlens_host)
                    self.assertIs(kw["chunk_indices"], meta.chunk_indices_chunk64_host)
                    scratch = kw["initial_state"]
                    np.testing.assert_array_equal(initial.swapaxes(-1,-2), scratch.data)
                    scratch.data += 1
                    return v, scratch, None

                out, final = probe.head_first(T,norm,q,k,v,g,b,state,0.125,meta,kernel)
                self.assertIs(out, v)
                np.testing.assert_array_equal(final.data, initial + 1)
                np.testing.assert_array_equal(state.data, initial)

    def test_bypass(self):
        q,k,v,g,b,state,meta = arguments()
        self.assertEqual("layout", probe.bypass_reason(T,q.contiguous(),k,v,g,b,state,meta))
        self.assertEqual("geometry", probe.bypass_reason(T,q,k,v,g,g.transpose(1,2),state,meta))
        self.assertEqual("backend_or_state", probe.bypass_reason(T,q,k,v,g,b,state.to("f2"),meta))
        meta.keep_meta = []
        self.assertEqual("empty_segments", probe.bypass_reason(T,q,k,v,g,b,state,meta))
        self.assertEqual("geometry", probe.bypass_reason(T,*arguments(rows=1)))

    def test_exact(self):
        a,b = Tensor(np.zeros(8,"f2")), Tensor(np.zeros(4,"f4"))
        c,d = Tensor(-a.data), Tensor(b.data + np.float32(1e-25))
        self.assertEqual(probe.exact(T, (a,b), (a,b)), [True]*4)
        self.assertEqual(probe.exact(T, (a,b), (c,d)), [False, True, False, True])
        b.data[0] = np.inf
        self.assertFalse(probe.exact(T, (a,b), (a,b))[-1])
        with self.assertRaises(RuntimeError):
            probe.exact(T, (a,b), (a,b.to("f2")))

    def test_reverse(self):
        values = Tensor(np.zeros(8, "f2")), Tensor(np.zeros(4, "f4"))
        trace = []

        class Event:
            def __init__(self, enable_timing):
                self.enabled = enable_timing

            def record(self):
                self.tick = sum(trace)

            def synchronize(self):
                pass

            def elapsed_time(self, other):
                return other.tick - self.tick

        t = SimpleNamespace(**vars(T), npu=SimpleNamespace(Event=Event))
        for reverse in [True, False]:
            trace.clear()
            got, report = probe.paired(t, lambda: trace.append(3) or values,
                                       lambda: trace.append(2) or values, reverse)
            self.assertEqual(trace, [2,3] if reverse else [3,2])
            self.assertTrue(report["ok"])
            self.assertIs(got, values)
            self.assertEqual([report["native_ms"], report["candidate_ms"]], [3,2])

    def test_default_off(self):
        with patch.dict(os.environ, {}, clear=True):
            probe.register()
            os.environ["GDN_PREFILL_MODE"] = "bad-mode"
            with self.assertRaises(RuntimeError):
                probe.register()
            os.environ.update(GDN_PREFILL_MODE="verify", GDN_PREFILL_OUT="relative")
            with self.assertRaises(RuntimeError):
                probe.register()


    def test_worker_binding(self):
        import sys
        from types import ModuleType

        q,k,v,g,b,state,meta = arguments()
        seen = []

        def fused(*args, **kwargs):
            seen.append("fused")
            return v, kwargs["initial_state"]

        def ordinary(*args):
            seen.append("native")
            return v, state

        def run(scheduler_output):
            return device.fla_gdn_prefill(q,k,v,g,b,state,0.125,meta,fused)

        device = type("BaseDeviceAdaptor", (), {"fla_gdn_prefill": staticmethod(ordinary)})
        ordinary.__module__ = "device_op"
        runner = SimpleNamespace(execute_model=run)
        modules = {}
        for name in ("vllm_ascend.device.device_op", "vllm_ascend.ops.gdn",
                     "vllm.third_party.flash_linear_attention.ops.l2norm"):
            parent = None
            parts = name.split(".")
            for idx, part in enumerate(parts):
                key = ".".join(parts[:idx+1])
                mod = modules.setdefault(key, ModuleType(key))
                if parent is not None:
                    setattr(parent, part, mod)
                parent = mod
        dop = modules["vllm_ascend.device.device_op"]
        dop.__name__, dop.BaseDeviceAdaptor = "device_op", device
        dop.__file__ = "device_op"
        owner = modules["vllm_ascend.ops.gdn"]
        owner.__file__, owner.DeviceOperator = "gdn", device
        modules["vllm.third_party.flash_linear_attention.ops.l2norm"].l2norm_fwd = norm
        modules["torch"] = SimpleNamespace(**vars(T), distributed=SimpleNamespace(
            get_world_size=lambda: 4, get_rank=lambda:0))
        from io import StringIO
        out = StringIO()
        with patch.object(Path, "open", return_value=out), patch.dict(sys.modules, modules), \
                patch.object(probe, "digest", side_effect=[
                    probe.PINS["device_op"], probe.PINS["gdn"], probe.PINS["norm"][0], "plugin"]):
            probe.attach(runner,"candidate",Path(__file__).parent,1)
            runner.execute_model(SimpleNamespace(num_scheduled_tokens={"decode":2}))
            runner.execute_model(SimpleNamespace(num_scheduled_tokens={"decode":2, "prompt":11},
                                                 scheduled_spec_decode_tokens={"decode":[1]}))
            self.assertEqual(seen, ["native", "fused"])
            events = [json.loads(row) for row in out.getvalue().splitlines()]
            self.assertEqual([x["event"] for x in events], ["init", "step"])
            self.assertEqual(events[1]["taken"], 1)
            self.assertTrue(all(events[1]["views"]))
            runner.execute_model = run
            device.fla_gdn_prefill = staticmethod(ordinary)

    def test_receipt_audit(self):
        from audit import audit
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            for rank in range(4):
                rows = [dict(event="init", mode="verify", every=49, plugin="plugin", native={"a":"h"})]
                for step in (1,2):
                    rows.extend([
                        dict(event="pair", step=step, call=step, eligible_id=1+(step-1)*49, rows=11,
                             output_equal=True, output_finite=True, state_equal=True, state_finite=True,
                             output_dtype="torch.bfloat16", state_dtype="torch.float32", ok=True,
                             native_ms=3+rank, candidate_ms=2+rank, reverse=step==2),
                        dict(event="step", step=step, calls=48, eligible=48, taken=48, checked=1,
                             skips={}, spec=1, scheduled=13, views=[True]*3,
                             q=[1,11,2,128], v=[1,11,4,128], returned=True)])
                path = root / f"gdn-prefill-{rank}.jsonl"
                lines = [json.dumps(dict(rank=rank, **x))+"\n" for x in rows]
                path.write_text("".join(lines))
            result = audit(root,"verify","plugin")
            self.assertFalse(result["full_adapter_check"])
            self.assertEqual(result["ranks"][0]["mixed_orders"]["BA"]["median_saving_ms"], 1)
            for invalid in (lines[:-1], lines[:1] + lines[2:], lines[:1] + lines[1:2] + lines[1:],
                            [x.replace('"state_equal": true','"state_equal": false') for x in lines],
                            [x.replace('"eligible": 48','"eligible": 47') for x in lines],
                            [x.replace('"scheduled": 13','"scheduled": 14') for x in lines]):
                path.write_text("".join(invalid))
                with self.assertRaises(ValueError):
                    audit(root,"verify","plugin")


if __name__ == "__main__":
    unittest.main()
