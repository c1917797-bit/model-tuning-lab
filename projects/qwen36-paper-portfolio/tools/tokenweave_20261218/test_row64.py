"""S64 probe regressions. All bytes are synthetic CPU data."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import inspect
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import q32free27
import row64 as r

try:
    import torch
except ImportError:
    torch = None


SOURCE = Path(__file__).with_name("cache41_probe.py").read_bytes()
Q32 = SOURCE.replace(b"65536", b"32768").replace(b"# Q64 diagnostics only.", b"# Q32 diagnostics only.")
PIN = "de3f5f4e2f21d57c70d48eeaee1492cca134771ba633c246bd58f27ac2a90cd0"


def sha(buf):
    return sha256(buf).hexdigest()


def probe():
    scope = dict(__file__="tw_observe.py")
    exec(compile(r.render(Q32), "<row64>", "exec"), scope)
    return NS(**scope)


def snapshot(c, rows, parts=None, groups=None):
    """Only for exercising the real forward, file and registration branches."""
    n = sum(q for _, _, q in rows)
    seq, slot = [], 1
    for _, _, q in rows:
        seq.append([list(range(slot, slot+q)), 1])
        slot += q
    maps = [seq, list(range(n))]
    states = []
    for i, k in c._ORDER64:
        count = n + (2*len(rows) if k == "conv" else 0)
        states.append([i, k, count*c._SIZES64[k], sha(str((i, k)).encode())])
        if parts is not None:
            parts[len(states)-1] = [sha(str((i, k, j)).encode()) for j in range(count)]
    if groups is not None:
        groups.extend(maps)
    return dict(sequence=seq, slots=sha(json.dumps(maps).encode()), states=states,
                metadata_groups=[int(i%4 == 3) for i in range(64)])


class Render(unittest.TestCase):
    def setUp(self):
        self.c = probe()

    def test_exact_input_and_observer_suffix(self):
        self.assertEqual(sha(Q32), r.S60)
        rendered = r.render(Q32)
        self.assertEqual(sha(rendered), PIN)
        self.assertEqual(rendered.count(b".cpu()"), Q32.count(b".cpu()"))
        for op in (b".data_ptr()", b".detach()", b".current_device()", b".tolist()"):
            self.assertEqual(rendered.count(op), Q32.count(op))
        body = q32free27.render("a"*64)
        self.assertEqual(r.append(body, Q32), body+b"\n"+rendered)
        for bad in (SOURCE, Q32+b"\n", rendered, bytearray(Q32)):
            with self.assertRaises(ValueError):
                r.render(bad)
        with self.assertRaises(ValueError):
            r.append(body+Q32, Q32)

    def test_no_warmup_mixed_singleton_or_full_width(self):
        for size in (1, 2, 13, 31, 32):
            rows = [[str(i), 32768, 1+i%2] for i in range(size)]
            self.assertFalse(self.c._select64(False, rows))
            self.assertEqual(self.c._select64(True, rows), 1 < size < 32)
            rows[-1][1] = 32767
            self.assertFalse(self.c._select64(True, rows))
            rows[-1] = ["late", 32768, 3]
            self.assertFalse(self.c._select64(True, rows))

    def test_exact_bytes_and_no_secondary_copy(self):
        c = self.c
        rows = [["x", 32768, 2], ["y", 32769, 1]]
        pieces = [None]*4
        with ThreadPoolExecutor(max_workers=3) as pool:
            for i, (kind, width) in enumerate((("k",512), ("v",512), ("ssm",786432), ("conv",5120))):
                parts = [bytes([j])*width for j in range(7 if kind == "conv" else 3)]
                raw = b"".join(parts)
                cpu = NS(device=NS(type="cpu"), numpy=lambda: memoryview(raw))
                whole = c._submit64(pool, cpu, kind, rows, i, pieces).result()
                original = c._submit64(pool, cpu, kind, rows, i, None).result()
                self.assertEqual(original, whole)
                self.assertEqual(whole, sha(raw))
                self.assertEqual(pieces[i], list(map(sha, parts)))
        with self.assertRaises(ValueError):
            c._digest64(cpu, "conv", 6, 0, [None])
        cpu.device.type = "npu"
        with self.assertRaises(ValueError):
            c._digest64(cpu, "conv", 7, 0, [None])

    def test_reject_bad_slot_binding_or_channel_order(self):
        c = self.c
        rows = [["x", 32768, 2], ["y", 32769, 1]]
        for kind in ("groups", "length", "layer", "slots"):
            groups, pieces = [], [None]*128
            data = snapshot(c, rows, pieces, groups)
            if kind == "groups":
                groups[1][0] += 1
            if kind == "length":
                pieces[0].pop()
            if kind == "layer":
                data["states"].reverse()
            if kind == "slots":
                data["slots"] = "0"*64
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                c._write64(io.StringIO(), None, {}, 1, "digest", "FULL", 1,
                           data, rows, pieces, groups)

    def test_real_forward_records_match_original_step_and_header(self):
        c = self.c
        class Graph:
            def replay(self):
                return 10
        class Runner:
            def _model_forward(self):
                return Graph().replay()

        # Windows does not reproduce POSIX private mode bits on stat.
        class Private(type(Path())):
            def stat(self, *args, **kwargs):
                stat = super().stat(*args, **kwargs)
                return os.stat_result((stat.st_mode & ~0o077, *stat[1:]))
        torch_stub = NS(distributed=NS(get_rank=lambda: 2), npu=NS(
            current_device=lambda: 2, is_current_stream_capturing=lambda: False))
        ctx = NS(cudagraph_runtime_mode=NS(name="FULL"))
        modules = {"torch": torch_stub, "tw_capture": NS(physical=lambda i: i+2, sha=lambda _: PIN),
                   "vllm.forward_context": NS(get_forward_context=lambda: ctx),
                   "vllm_ascend.worker.model_runner_v1": NS(NPUModelRunner=Runner),
                   "vllm_ascend.compilation.acl_graph": NS(UpdatableGraph=Graph)}

        def fake_full(t, runner, ctx, rows, pool, parts, groups):
            return snapshot(c, rows, parts, groups)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules), \
             patch.dict(os.environ, Q38_OBSERVE=str(Path(tmp)/"q38_observe"),
                        Q38_OBSERVE_LENGTH="32768", HCCL_DETERMINISTIC="true",
                        Q38_WEAVE_DIR=str(Path(tmp)/"q38_weave")):
            env = c._install41.__globals__
            env.update(_full41=fake_full, digest=lambda prompt: "a"*64,
                       _Path41=Private if os.name == "nt" else Path)
            c._install41()
            first = Runner._model_forward
            c._install41()
            self.assertIs(first, Runner._model_forward)
            run = Runner()
            run.requests = {j: NS(prompt_token_ids=range(32768)) for j in range(32)}
            try:
                for size, start in ((1,32768), (13,32768), (32,32768), (8,32767),
                                    (13,33261), (2,33277), (1,33278)):
                    run.input_batch = NS(req_ids=list(range(size)), num_computed_tokens_cpu=[start]*size)
                    run.query_start_loc = NS(np=list(range(0, 2*size, 2))+[2*size-1])
                    self.assertEqual(run._model_forward(), 10)
            finally:
                locals_ = inspect.getclosurevars(first).nonlocals
                for name in ("stream", "stream64"):
                    if locals_[name] is not None:
                        locals_[name].close()
                locals_["pool"].shutdown()
            cache = Path(tmp)/"q38_cache41"
            other = Path(tmp)/"q38_row64"
            def read(directory):
                path = directory/"rank-2.jsonl"
                self.assertEqual(list(directory.iterdir()), [path])
                return [json.loads(line) for line in path.read_bytes().splitlines()]
            header, *frames = read(cache)
            records = read(other)
            self.assertEqual(len(frames), 7)
            self.assertEqual([x["step"] for x in records], [5, 6])
            for item in records:
                orig = frames[item["step"]-1]
                self.assertNotIn("rows", orig)
                self.assertNotIn("groups", orig)
                meta = {k: item[k] for k in header}
                self.assertEqual(meta, dict(header, schema=64))
                for key in ("layout", "step", "mode", "replay", "states"):
                    self.assertEqual(item[key], orig[key])
                self.assertEqual(sha(json.dumps(item["groups"]).encode()), orig["slots"])
                self.assertEqual(len(item["rows"]), 128)
                self.assertEqual(len(item["rows"][0]), 2*len(orig["sequence"])-1)
                self.assertEqual(len(item["rows"][1]), 4*len(orig["sequence"])-1)

    @unittest.skipIf(torch is None, "optional CPU torch fixture")
    def test_full41_preserves_original_hashes_and_logical_index_order(self):
        calls = []
        class DeviceView(torch.Tensor):
            @property
            def device(self):
                return NS(type="npu", index=0)
            def cpu(self):
                calls.append(1)
                return self.as_subclass(torch.Tensor)

        old = {}
        exec(compile(Q32, "<cache41_probe>", "exec"), old)
        c = self.c
        rows = [["x", 32768, 2], ["y", 32770, 1]]
        t = NS(npu=NS(current_device=lambda: 0), bfloat16=torch.bfloat16, float32=torch.float32,
               uint8=torch.uint8, cat=torch.cat, index_select=torch.index_select)
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        layers, metadata = [], {}
        gdn, kv = object(), object()
        for i in range(64):
            name = str(i)
            if i%4 == 3:
                a = torch.zeros((1,64,1,256), dtype=torch.bfloat16)
                b = torch.zeros_like(a)
                a[0,2].fill_(9)
                block = NS(layer_name=name)
                layers.append(NS(self_attn=NS(attn=block)))
                metadata[name] = kv
            else:
                a = torch.zeros((4,4,2560), dtype=torch.bfloat16)
                b = torch.zeros((4,12,128,128), dtype=torch.float32)
                b[2].fill_(1)
                a[1,2].fill_(3)
                block = NS(prefix=name)
                layers.append(NS(linear_attn=block))
                metadata[name] = gdn
            block.kv_cache = (a.as_subclass(DeviceView), b.as_subclass(DeviceView))
        model = NS(model=NS(model=NS(layers=layers)))
        ctx = NS(attn_metadata=metadata)
        parts, groups = [None]*128, []
        with ThreadPoolExecutor(max_workers=3) as pool:
            for code in (old, c._full41.__globals__):
                code["_kv41"] = lambda *a: (torch.tensor([2,0,1]), [2,0,1])
                code["_gdn41"] = lambda *a: [[[2,3],2], [[1],0]]
            reference = old["_full41"](t, model, ctx, rows, pool)
            self.assertEqual(len(calls), 128)
            calls.clear()
            got = c._full41(t, model, ctx, rows, pool, parts, groups)
        self.assertEqual(len(calls), 128)
        self.assertEqual(got, reference)
        self.assertEqual(groups, [[[[2,3],2], [[1],0]], [2,0,1]])
        self.assertEqual(sha(json.dumps(groups).encode()), got["slots"])
        self.assertEqual(len(parts[0]), 3)
        self.assertEqual(parts[0][1], parts[0][2])
        self.assertNotEqual(parts[0][0], parts[0][1])
        self.assertEqual(len(parts[1]), 7)
        self.assertEqual(len(set(parts[1][:6])), 1)
        self.assertNotEqual(parts[1][0], parts[1][6])
        self.assertNotEqual(parts[6][0], parts[6][1])


if __name__ == "__main__":
    unittest.main()
