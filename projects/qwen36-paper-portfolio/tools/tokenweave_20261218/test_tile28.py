"""CPU routing and receipt contracts only. NZ and the four workers are simulated."""
import importlib.util
import json
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import mix27 as m
import test_mix27 as fixture


def load(name):
    spec = importlib.util.spec_from_file_location(name, m.HERE / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def select(mode):
    # Load fresh modules so instantiate() binds exactly what a worker imports.
    with patch.dict(os.environ, {"Q38_TILE28": mode}):
        tile = load("tile28")
        with patch.dict(sys.modules, {"tile28": tile}):
            internal = load("internal28")
    return tile, internal


def fmt(w):
    return getattr(w, "simulated_format", 2)


def cast(w, target):
    out = w.clone()
    out.simulated_format = target
    return out


class TileReplay(unittest.TestCase):
    setUpClass = classmethod(fixture.Replay.setUpClass.__func__)
    setUp = fixture.Replay.setUp

    def prepare(self, n):
        args, cpu = fixture.Replay.prep(self, n)
        t, _, d, *_ = args
        t.npu.config = SimpleNamespace(allow_internal_format=False)
        calls = []

        def linear(x, w):
            if w.shape != d["wup"].shape:
                return cpu.linear(x, w)
            calls.append((w, len(x), t.npu.config.allow_internal_format))
            cpu.op("wup", x, 3)
            return torch.nn.functional.linear(x.float(), w.float()).bfloat16()

        t.nn.functional.linear = linear
        return args, calls

    @staticmethod
    def small_pack(t, w, mode):
        if mode == "T":
            return w.t().contiguous().t()
        if mode == "Z":
            return cast(w, 29)
        raise AssertionError(mode)

    def test_pins_and_import_modes(self):
        with self.assertRaisesRegex(RuntimeError, "unknown mode"):
            select("D")
        t, bad = select("T")
        z, internal = select("Z")
        with self.assertRaisesRegex(RuntimeError, "explicit Z"):
            bad.plan(None)
        plans = [entry.plan(None)[0] for entry in (t, z, internal)]
        self.assertEqual(len({p["pin"] for p in plans}), 3)
        self.assertEqual(plans[2]["tile28_pin"], plans[1]["pin"])
        for cfg, mode in zip(plans, "TZZ"):
            self.assertEqual(cfg["pin"], m.identity({k:v for k,v in cfg.items() if k != "pin"}))
            self.assertEqual(cfg["order"], [["C",mode], [mode,"C"]] * 7)
            self.assertEqual(cfg["variants"]["C"], self.cfg["variants"]["C"])
            self.assertNotEqual(cfg["variants"]["C"], cfg["variants"][mode])
            for layout in cfg["layouts"].values():
                self.assertEqual(layout["C"]["pieces"], layout[mode]["pieces"])
                self.assertEqual(layout["C"]["order_sha256"], layout[mode]["order_sha256"])
                self.assertEqual(layout[mode]["weight"]["kind"], mode)
        with patch.dict(internal.PINS, {"tile28.py": "0"*64}):
            with self.assertRaisesRegex(RuntimeError, "changed packing"):
                internal.plan(None)

    def test_actual_bf16_transpose_and_nz_guards(self):
        tile, _ = select("T")
        w = torch.zeros((8704,5120), dtype=torch.bfloat16)
        w[0,1] = 1
        w[-1,-1] = -0.0
        p = tile.packed(torch, w, "T")
        self.assertEqual(p.stride(), (1,8704))
        self.assertNotEqual(w.data_ptr(), p.data_ptr())
        del p
        with self.assertRaisesRegex(RuntimeError, "source shape"):
            tile.packed(torch, w[1:], "T")
        with self.assertRaisesRegex(ValueError, "unapproved"):
            tile.packed(torch, w, "D")
        npu = SimpleNamespace(get_npu_format=fmt, npu_format_cast=cast)
        with patch.dict(sys.modules, {"torch_npu": npu}):
            self.assertEqual(fmt(tile.packed(torch, w, "Z")), 29)
            w.simulated_format = 29
            with self.assertRaisesRegex(RuntimeError, "already NZ"):
                tile.packed(torch, w, "Z")
            w.simulated_format = 2
            npu.npu_format_cast = lambda x, target: x
            with self.assertRaisesRegex(RuntimeError, "NZ not active"):
                tile.packed(torch, w, "Z")

            def drift(x, target):
                y = cast(x, target)
                if target == 2:
                    y[-1,-1] = 0.0
                    self.assertTrue(torch.equal(y,w))
                return y

            npu.npu_format_cast = drift
            with self.assertRaisesRegex(RuntimeError, "weight drift"):
                tile.packed(torch, w, "Z")

    def test_internal_requires_both_formats(self):
        tile, entry = select("Z")
        args, calls = self.prepare(7184)
        npu = SimpleNamespace(get_npu_format=fmt)
        with patch.dict(sys.modules, {"torch_npu":npu}):
            for src,dst in ((0,29),(2,2)):
                with self.subTest(src=src,dst=dst), patch.object(
                    tile,"packed",side_effect=lambda t,w,mode:cast(w,dst)
                ):
                    args[2]["wup"].simulated_format = src
                    with self.assertRaisesRegex(RuntimeError, "ND/NZ activation"):
                        entry.preflight(*args)
        self.assertFalse(calls)

    def test_bypass_and_one_bit_drift_abort_preflight(self):
        tile, _ = select("T")
        session = tile.Session(None, 0)
        session.frames = list(m.FRAMES)
        args, _ = self.prepare(7184)
        with patch.object(tile, "packed", side_effect=lambda t,w,mode:w):
            with self.assertRaisesRegex(RuntimeError, "packing bypass"):
                session.execute(*args)
        original = args[0].nn.functional.linear

        def flip(x,w):
            result = original(x,w)
            if w.shape == (8,4) and w is not args[2]["wup"]:
                result.view(torch.int16)[0,0] ^= 1
            return result

        with patch.object(tile, "packed", side_effect=self.small_pack), \
             patch.object(args[0].nn.functional, "linear", side_effect=flip), \
             patch.object(m.screen.base, "burst", side_effect=AssertionError):
            rec = session.execute(*args)
        self.assertEqual(rec["full"]["C"], [])
        self.assertIn("up", rec["full"]["T"])
        self.assertNotIn("complete", rec)
        self.assertEqual(session.passed, 0)
        self.assertEqual(list(session), m.FRAMES)

    def test_both_arm_paths_and_audit(self):
        for mode, internal in (("T",False), ("Z",False), ("Z",True)):
            tile, stage = select(mode)
            entry = stage if internal else tile
            with self.subTest(mode=mode,internal=internal), \
                 patch.object(tile, "packed", side_effect=self.small_pack) as pack, \
                 patch.dict(sys.modules, {"torch_npu":SimpleNamespace(get_npu_format=fmt)}):
                session = entry.Session(None, 0)
                session.frames = list(m.FRAMES)
                cfg = session.cfg
                frames = []
                for i,(step,layer,n) in enumerate(session):
                    args, calls = self.prepare(n)
                    row = session.execute(*args)
                    self.assertTrue(row["complete"])
                    self.assertEqual(pack.call_count, i+1)
                    self.assertEqual(pack.call_args.args[2], mode)
                    self.assertEqual(row["variants"], cfg["variants"])
                    order = [tile.ARMS] if i<4 else [tile.ARMS] + cfg["order"]
                    pieces = cfg["layouts"][str(n)]["C"]["pieces"]
                    expected = [(arm,size) for pair in order for arm in pair
                                for _ in range(1 if i<4 else m.BURST) for size in pieces]
                    actual = [("C" if w is args[2]["wup"] else mode,size) for w,size,_ in calls]
                    self.assertEqual(expected, actual)
                    self.assertTrue(all(enabled == internal for _,_,enabled in calls))
                    self.assertEqual(len({id(w) for w,_,_ in calls}), 2)
                    row.update(step=step,layer=layer,rows=n)
                    frames.append(row)
                self.assertEqual(len(frames),8)
                out = self.stack.parent / (cfg["stage"] + mode) / "results"
                out.mkdir(parents=True)
                (out.parent/"exit_code").write_text("0")

                def audit():
                    for rank in range(4):
                        doc = dict(rank=rank,physical=rank+2,config=cfg,frames=frames)
                        (out/f"rank-{rank}.json").write_text(json.dumps(doc))
                    with patch.object(m.runner.tw_inputs, "private"):
                        return entry.audit(None, out, cfg["pin"])

                report = audit()
                self.assertEqual(report["exact_chain_checks"],2272)
                self.assertEqual(set(report["eligible_for_holdout"]),{mode})
                self.assertFalse(report["model_claim"] or report["formal"])
                frames[-1]["samples"][3]["order"] = tile.sequence(2)
                with self.assertRaisesRegex(RuntimeError,"order"):
                    audit()
                frames[-1]["samples"][3]["order"] = tile.sequence(3)
                frames[0]["calls"][mode][0][1] += 1
                with self.assertRaisesRegex(RuntimeError,"preflight"):
                    audit()


if __name__ == "__main__":
    unittest.main()
