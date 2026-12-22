"""S44 synthetic CPU controls. No model or performance claims."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import prefetch44 as pf
import test_joint41 as prev
from test_weave import Queue


class Replay(unittest.TestCase):
    setUpClass = classmethod(prev.Replay.setUpClass.__func__)
    setUp = prev.Replay.setUp

    def engine(self):
        lib = pf.engine()
        lib.weights = lambda width: ("wo", "wup", "wq") if width == 5 else pf.joint.select37.weights(width)
        names = lib.choices("goz", pf.MODE)
        spec = lib.spec(dict.fromkeys(lib.KEYS.values(), 2), names, 5)
        table = {str(step): [spec]*4 for step, _, _ in self.geom}
        return lib, lib.configure(self.prev, self.geom, table, names, None)

    def inputs(self, n):
        args = prev.Replay.prep(self, n)
        cpu = args[0].npu
        cpu.main.npu_stream, cpu.comm.npu_stream = 1, 2
        cpu.private = Queue(cpu)
        cpu.private.npu_stream = 3
        cpu.Stream = lambda: cpu.private
        cpu.requests = []

        def request(wup, dependency, size):
            self.assertIsNone(dependency)
            self.assertEqual(self.fake.get_npu_format(wup), 29)
            self.assertEqual(size, wup.numel() * wup.element_size())
            self.assertIs(cpu.active, cpu.private)
            cpu.requests.append((wup, size))
            cpu.op("prefetch", wup, 7)
        self.fake.npu_prefetch = request
        return args

    def test_schedule(self):
        lib, cfg = self.engine()
        self.assertEqual(cfg["stage"], "prefetch44")
        self.assertEqual(cfg["program_sha256"]["C"], cfg["parent_core_sha256"])
        self.assertNotEqual(cfg["program_sha256"]["C"], cfg["program_sha256"]["Z"])
        self.assertEqual(cfg["threshold_both_clocks_ms"], 0.261)
        for step, _, n in self.geom:
            args = self.inputs(n)
            cpu = args[0].npu
            info = {}
            pre, _ = lib.kernels(cfg, self.geom, step, 0, info)
            row = pre(*args)
            self.assertTrue(row["complete"])
            self.assertEqual(row["full"], {"C": [], "Z": []})
            for arm in ("C", "Z"):
                self.assertEqual(row["calls"][arm], pf.m.schedule(cfg["layouts"][str(n)][arm]))
                self.assertEqual(sum(name == "ar" for name, _ in row["calls"][arm]), 6)
            self.assertEqual(info["formats"]["actual"]["C"], info["formats"]["actual"]["Z"])
            self.assertEqual(info["formats"]["changes"], [])
            self.assertEqual(len(cpu.requests), 1)
            rec = info["prefetch44"]
            self.assertEqual(rec["requested_bytes"], 64)
            self.assertEqual(rec["streams"], dict(main=1, communication=2, prefetch=3))
            ops = [call[0] for call in cpu.calls]
            i = ops.index("prefetch")
            self.assertEqual(cpu.calls[i-1][:2], ("wait", cpu.private))
            self.assertEqual(ops[:i].count("wup"), 3)
            self.assertEqual(ops[i+1], "wo")
            first = ops.index("wup", i+1)
            self.assertEqual(ops[i:first].count("wo"), 3)
            self.assertEqual(cpu.calls[first-1], ("wait", cpu.main, cpu.private.clock))

    def test_refuse_stream_alias_or_missing_operator(self):
        lib, cfg = self.engine()
        step, _, n = self.geom[0]
        for issue in ("main", "comm", "missing", "reject"):
            with self.subTest(issue):
                args = self.inputs(n)
                cpu = args[0].npu
                if issue in ("main", "comm"):
                    cpu.private.npu_stream = getattr(cpu, issue).npu_stream
                elif issue == "missing":
                    del self.fake.npu_prefetch
                else:
                    def reject(*params):
                        raise RuntimeError("operator rejected")
                    self.fake.npu_prefetch = reject
                info = {}
                pre, _ = lib.kernels(cfg, self.geom, step, 0, info)
                with self.assertRaisesRegex(RuntimeError, "stream alias|missing|operator rejected"):
                    pre(*args)
                self.assertIs(cpu.active, cpu.main)
                if issue == "reject":
                    self.assertFalse(info["prefetch44"]["drained"])

    def test_lease(self):
        args = self.inputs(7184)
        t, _, d, comm, _ = args
        w = self.fake.npu_format_cast(d["wup"], 29)
        lane = pf.Lane(t, self.fake, w, comm)
        with self.assertRaisesRegex(RuntimeError, "lease"):
            lane.issue(d["wup"])
        lane.issue(w)
        with self.assertRaisesRegex(RuntimeError, "lease"):
            lane.issue(w)
        lane.acquire()
        with self.assertRaisesRegex(RuntimeError, "wait order"):
            lane.acquire()
        pf.verify(lane.close(), 1)

    def test_candidate_bit_error_blocks_measurement(self):
        lib, cfg = self.engine()
        args = self.inputs(self.geom[0][-1])
        t = args[0]
        linear = t.nn.functional.linear
        def corrupt(x, w):
            y = linear(x, w)
            if t.npu.requests and w is t.npu.requests[0][0]:
                y.view(torch.int16)[0, 0] ^= 1
            return y
        t.nn.functional.linear = corrupt
        sess = lib.session(cfg, self.geom, self.geom, 0)
        with patch.object(pf.m.screen.base, "burst", side_effect=AssertionError):
            row = sess.execute(*args)
        self.assertFalse(row.get("complete"))
        self.assertEqual(row["full"]["C"], [])
        self.assertIn("up", row["full"]["Z"])
        self.assertEqual(sess.passed, 0)
        self.assertEqual(list(sess), self.geom)

    def test_bursts_and_review(self):
        lib, cfg = self.engine()
        frames = [dict(step=s, rows=n, layer=l) for s, l, n in self.geom]
        sess = lib.session(cfg, frames, self.geom, 0)
        data = []
        for frame in sess:
            args = self.inputs(frame["rows"])
            rec = sess.execute(*args)
            self.assertTrue(rec["complete"])
            self.assertEqual(len(args[0].npu.requests), 1 if len(data) < 4 else 90)
            self.assertEqual(len({id(w) for w, _ in args[0].npu.requests}), 1)
            data.append(dict(rec, **frame))
        self.assertEqual(len(data), 8)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "results"
            out.mkdir()
            (root / "exit_code").write_text("0")
            def read(edit=None):
                for rank in range(4):
                    doc = dict(rank=rank, physical=rank+2, config=cfg, frames=deepcopy(data))
                    for row in doc["frames"]:
                        row["chain32"].update(rank=rank, physical=rank+2)
                        row["chain32"]["prefetch44"].update(pid=2000+rank)
                    if edit and rank == 3:
                        doc["frames"][7]["chain32"]["prefetch44"].update(edit)
                    (out / f"rank-{rank}.json").write_text(json.dumps(doc))
                with patch.object(lib.runner.tw_inputs, "private"):
                    return lib.review(out, cfg)
            summary = read()
            self.assertEqual(summary["exact_chain_checks"], 2272)
            self.assertEqual(summary["comparison"], "goz_pf_vs_goz")
            self.assertEqual(summary["prefetch44"]["calls"], 1456)
            self.assertEqual(summary["prefetch44"]["requested_bytes"], 1456*64)
            self.assertEqual(summary["prefetch44"]["measured_calls"], 1152)
            self.assertFalse(summary["formal"] or summary["q64_measured"])
            for edit in (dict(issued=89), dict(recycled=91), dict(waited=True), dict(drained=False),
                         dict(pid=2001), dict(requested_bytes=0), dict(dependency="weight"),
                         dict(streams=dict(main=1, communication=2, prefetch=2))):
                with self.subTest(edit), self.assertRaisesRegex(RuntimeError, "prefetch"):
                    read(edit)
            data[0]["calls"]["Z"][2][1] += 1
            with self.assertRaisesRegex(RuntimeError, "preflight"):
                read()


if __name__ == "__main__":
    unittest.main()
