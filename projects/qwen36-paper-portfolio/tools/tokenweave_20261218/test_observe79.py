"""Exercise the rendered S79 observer on CPU, with fake device clocks."""
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch
import observe79 as o
import q32free27
import tw_capture


SOURCE = Path(o.__file__).with_name("cache41_probe.py").read_bytes()
Q32 = SOURCE.replace(b"65536", b"32768").replace(b"# Q64 diagnostics only.", b"# Q32 diagnostics only.")
TAIL = [[str(i), 33261-2*i, 2] for i in range(12)] + [["x", 33278, 1]]
MIXED = [["a", 16128, 7168], ["b", 32800, 2]]


class Private(type(Path())):
    # Windows stat does not expose POSIX permission bits.
    def stat(self, *args, **kwargs):
        state = super().stat(*args, **kwargs)
        return os.stat_result((state.st_mode & ~0o077, *state[1:]))


def probe():
    scope = dict(__file__="tw_observe.py")
    exec(compile(o.render(Q32), "<S79>", "exec"), scope)
    return scope


class Observer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = (Private if os.name == "nt" else Path)(tmp.name)
        self.env = probe()
        self.rank = 0
        self.clock = []
        self.sync = []
        self.t = NS(npu=NS(current_device=lambda: self.rank, Event=self.event,
                           is_current_stream_capturing=lambda: False),
                    distributed=NS(get_rank=lambda: self.rank), uint8=torch.uint8)
        # A non-contiguous slice of a larger allocation with nonzero offset.
        q = torch.arange(64).to(torch.bfloat16).reshape(1, 4, 4, 4)[:, 1:, :, 1:]
        state = q.float().transpose(-1, -2)
        self.kw = dict(q=q, k=q+1, v=q+2, g=q[..., 0].float(), beta=q[..., 1],
                       initial_state=state, scale=0.125, fused_fwd=object(),
                       prebuilt_meta=NS(cu_seqlens_host=torch.tensor([0, 2, 3]),
                                        chunk_indices_chunk64_host=((0, 0), (1, 0)), keep_meta=None))
        self.answer = (q.transpose(1, 2), state+1)
        self.native = Mock(return_value=self.answer)
        self.dev = NS(fla_gdn_prefill=self.native, unrelated=object())
        self.gdn = NS(DeviceOperator=self.dev)
        modules = {"vllm_ascend.ops": NS(gdn=self.gdn)}
        for item in (patch.dict(sys.modules, modules),
                     patch.object(tw_capture, "physical", lambda rank: rank+2)):
            item.start()
            self.addCleanup(item.stop)

    def event(self, *, enable_timing):
        self.assertIs(enable_timing, True)
        e = NS()
        def record():
            e.index = len(self.clock)
            self.clock.append(e)
        e.record = record
        e.synchronize = lambda: self.sync.append(e.index)
        e.elapsed_time = lambda other: (other.index-e.index)*0.125
        return e

    def forward(self):
        self.assertIs(self.gdn.DeviceOperator.unrelated, self.dev.unrelated)
        return self.gdn.DeviceOperator.fla_gdn_prefill(**self.kw)

    def watch(self, step, rows, body=None):
        call = Mock(side_effect=body or self.forward)
        try:
            return self.env["_watch79"](self.t, self.root, step, rows, call)
        finally:
            call.assert_called_once_with()
            self.assertIs(self.gdn.DeviceOperator, self.dev)

    def folder(self):
        return self.root/("private79-r%d" % self.rank)

    def events(self):
        return [json.loads(x) for x in (self.folder()/"events.jsonl").read_bytes().splitlines()]

    def test_pinned_parent_and_full_observer_render(self):
        self.assertEqual(sha256(Q32).hexdigest(), o.PARENT)
        live = o.render(Q32)
        self.assertEqual(live, Q32.replace(o.ANCHOR, o.CHANGED)+o.LIVE)
        compile(q32free27.render("a"*64)+b"\n"+live, "<full S79>", "exec")
        for wrong in (SOURCE, Q32+b" ", live, Q32.replace(o.ANCHOR, b"")):
            with self.assertRaises(ValueError):
                o.render(wrong)

    def test_unselected_shapes_preserve_original_without_events(self):
        for step, rows in enumerate(([["a", 32768, 1]], [["a", 32768, 2]],
                                     [["a", 32767, 1], ["b", 32768, 2]],
                                     [["a", 0, 256], ["b", 32768, 2]],
                                     [["a", 0, 7168], ["b", 16384, 2]]), 1):
            self.assertIs(self.watch(step, rows), self.answer)
            self.assertEqual(self.native.call_count, step)
        self.assertFalse(self.clock)
        self.assertEqual(self.env["_seen79"], {})
        self.assertFalse(self.folder().exists())

    def test_mixed_and_tail_counts_are_independent(self):
        for i in range(1, 42):
            self.assertIs(self.watch(2*i, MIXED), self.answer)
            if i <= 10:
                self.assertIs(self.watch(2*i+1, TAIL), self.answer)
        self.assertEqual(self.native.call_count, 51)
        rows = self.events()
        self.assertEqual([x["step"] for x in rows if x["group"] == "mixed"], [16, 80])
        tail = [x for x in rows if x["group"] == "tail"]
        self.assertEqual([x["occurrence"] for x in tail], list(range(1, 11)))
        self.assertEqual([x["occurrence"] for x in tail if x["saved"]], [1, 2, 9])
        self.assertEqual(sum(len(x["saved"]) for x in rows), 5)
        self.assertEqual(self.sync, list(range(3, 48, 4)))

    def test_native_once_each_timing_and_logical_sample_bytes(self):
        def run():
            for _ in range(5):
                self.assertIs(self.forward(), self.answer)
            return self.answer
        self.assertIs(self.watch(822, TAIL, run), self.answer)
        self.assertEqual(self.native.call_count, 5)
        self.assertTrue(all(call.kwargs[k] is value for call in self.native.call_args_list
                            for k, value in self.kw.items()))
        line, = self.events()
        self.assertEqual((line["step"], line["rank"], line["pid"]), (822, 0, os.getpid()))
        self.assertEqual(line["layout"], sha256(json.dumps(TAIL, separators=(",", ":")).encode()).hexdigest())
        self.assertEqual(line["widths"], [2]*12+[1])
        self.assertEqual((line["queries"], line["us"], line["forward_us"]), ([3]*5, [125]*5, 1375))
        self.assertEqual([x["name"] for x in line["saved"]], ["s822-f%d"%i for i in range(4)])
        sample = line["saved"][0]
        loc = self.folder()/sample["name"]
        raw = (loc/"meta.json").read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), sample["sha256"])
        doc = json.loads(raw)
        self.assertEqual((doc["scale"], doc["cu"], doc["chunks"], doc["keep"]),
                         (0.125, [0, 2, 3], [[0, 0], [1, 0]], None))
        values = {k:self.kw[k] for k in ("q","k","v","g","beta","initial_state")}
        values.update(out=self.answer[0], last=self.answer[1])
        for name, value in values.items():
            data = (loc/(name+".bin")).read_bytes()
            self.assertEqual(data, value.contiguous().view(torch.uint8).numpy().tobytes())
            self.assertEqual(doc[name], dict(shape=list(value.shape), stride=list(value.stride()),
                                             dtype=str(value.dtype), bytes=value.numel()*value.element_size(),
                                             sha256=sha256(data).hexdigest()))

    def test_native_and_save_exceptions_restore_operator_without_retry(self):
        self.native.side_effect = RuntimeError("native failed")
        with self.assertRaisesRegex(RuntimeError, "native failed"):
            self.watch(1, TAIL)
        self.native.side_effect = None
        with patch.dict(self.env, _save79=Mock(side_effect=OSError("save failed"))):
            with self.assertRaisesRegex(OSError, "save failed"):
                self.watch(2, TAIL)
        self.assertEqual(self.native.call_count, 2)
        self.assertFalse((self.folder()/"events.jsonl").exists())
        self.assertFalse(self.sync)

    def test_device_mismatch_fails_before_forward(self):
        with patch.object(tw_capture, "physical", lambda rank: rank):
            with self.assertRaisesRegex(ValueError, "device"):
                self.env["_watch79"](self.t, self.root, 1, TAIL, self.forward)
        self.native.assert_not_called()
        self.assertIs(self.gdn.DeviceOperator, self.dev)
        self.assertFalse(self.folder().exists())

    def test_four_rank_read_and_corruption(self):
        for self.rank in range(4):
            self.env = probe()
            self.assertIs(self.watch(822, TAIL), self.answer)
        summary = o.read(self.root)
        self.assertEqual([(x["events"],x["calls"],x["samples"]) for x in summary], [(1,1,1)]*4)
        log = self.folder()/"events.jsonl"
        original = log.read_bytes()
        self.assertEqual(summary[3]["event_sha256"], sha256(original).hexdigest())
        for delta in (dict(rank=2), dict(queries=[]), dict(us=[])):
            log.write_text(json.dumps(dict(json.loads(original), **delta)))
            with self.assertRaises(ValueError):
                o.read(self.root)
        log.write_bytes(original)
        (self.folder()/"s822-f0"/"meta.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            o.read(self.root)

    def test_installed_forward_gates_and_preserves_return_and_layout(self):
        class Graph:
            def replay(self):
                return 1
        class Runner:
            def _model_forward(self, token, *, named):
                return real(token, named=named)
        real = Mock(side_effect=lambda token, named: self.forward())
        ctx = NS(cudagraph_runtime_mode=NS(name="FULL"))
        modules = {"torch": self.t, "vllm.forward_context": NS(get_forward_context=lambda: ctx),
                   "vllm_ascend.worker.model_runner_v1": NS(NPUModelRunner=Runner),
                   "vllm_ascend.compilation.acl_graph": NS(UpdatableGraph=Graph)}
        runner = Runner()
        runner.requests = {i:NS(prompt_token_ids=range(32768)) for i in (0,1)}
        runner.input_batch = NS(req_ids=[0,1], num_computed_tokens_cpu=[32768,32769])
        runner.query_start_loc = NS(np=[0,2,3])
        self.env.update(_Path41=type(self.root), _full41=Mock(return_value={}), digest=lambda _: "a"*64)
        with patch.dict(sys.modules, modules), patch.dict(os.environ,
                Q38_OBSERVE=str(self.root/"q38_observe"), Q38_WEAVE_DIR="enabled",
                Q38_OBSERVE_LENGTH="32768", HCCL_DETERMINISTIC="true"):
            self.env["_install41"]()
            fn = Runner._model_forward
            self.env["_install41"]()
            self.assertIs(Runner._model_forward, fn)
            try:
                for step,(mode,enabled) in enumerate((("FULL","yes"),("NONE",""),("NONE","yes")),1):
                    ctx.cudagraph_runtime_mode.name = mode
                    os.environ["Q38_WEAVE_DIR"] = enabled
                    self.assertIs(runner._model_forward(step,named=mode), self.answer)
                    real.assert_called_with(step,named=mode)
                    self.assertEqual(real.call_count, step)
                    self.assertEqual(self.native.call_count, step)
            finally:
                handles = inspect.getclosurevars(fn).nonlocals
                if handles["stream"] is not None:
                    handles["stream"].close()
                if handles["pool"] is not None:
                    handles["pool"].shutdown()
        path = self.root/"q38_cache41"/"rank-0.jsonl"
        header, *frames = map(json.loads, path.read_bytes().splitlines())
        self.assertEqual([f["step"] for f in frames], [1,2,3])
        self.assertEqual(header["length"], 32768)
        event, = self.events()
        self.assertEqual((event["step"],event["layout"]), (3,frames[2]["layout"]))


if __name__ == "__main__":
    unittest.main()
