"""Offline contracts for the S83 CRC sources, evaluator and sealed case layout."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import evaluate83 as ev
import prepare83 as prep
import tri21_flow
import tw_stream


HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "evaluate83.py"
TEMPLATE = (HERE / "coda83.py").read_text(encoding="utf-8")
NATIVE = (HERE / "native83.py").read_text(encoding="utf-8")


class Sources(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for name, text in (("native83.py", NATIVE), ("coda83.py", TEMPLATE)):
            (self.root/name).write_bytes(text.encode("utf-8"))

    def test_isolated_sources_and_real_cli(self):
        pins = prep.sources(self.root)
        self.assertEqual(list(pins), ["native", *(row[0] for row in prep.CANDIDATES)])
        self.assertEqual(len(set(pins.values())), len(pins))
        for name, digest in pins.items():
            dest = self.root/"src"/name
            kernel = dest/ev.KERNEL
            self.assertEqual(list(dest.iterdir()), [kernel])
            text = ev.read(kernel, digest).decode("utf-8")
            if name == "native":
                self.assertEqual(text, NATIVE)
            else:
                _, height, div = next(row for row in prep.CANDIDATES if row[0] == name)
                self.assertIn(f"TILE = ({height}, 64, 64)", text)
                self.assertIn(f"USE_DIV = {div}", text)
            for phase in ("build", "install"):
                result = subprocess.run([sys.executable, "-B", str(SCRIPT), phase,
                                         "--campaign", "never-read.json"], cwd=dest,
                                        capture_output=True, timeout=20)
                self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(list(dest.iterdir()), [kernel])
        with self.assertRaises(FileExistsError):
            prep.sources(self.root)
        with self.assertRaisesRegex(ValueError, "digest"):
            ev.read(self.root/"src"/"native"/ev.KERNEL, pins["m64div"])

    def test_reject_drift_and_duplicate_sources(self):
        for anchor in ("TILE = (64, 64, 64)", "USE_DIV = True"):
            for src in (TEMPLATE.replace(anchor, ""), TEMPLATE + "\n" + anchor):
                with self.assertRaisesRegex(ValueError, "ambiguous"):
                    list(prep.variants(src))
        (self.root/"native83.py").write_bytes(TEMPLATE.encode())
        with self.assertRaisesRegex(ValueError, "unidentifiable"):
            prep.sources(self.root)

    def test_campaign_binding_and_exclusive_write(self):
        cfg = ev.campaign([ev.case(*entry, 130.0) for entry in ev.CASES])
        self.assertEqual(cfg["adapter_sha256"], sha256(SCRIPT.read_bytes()).hexdigest())
        self.assertEqual((cfg["operator"], cfg["dsl"], cfg["evaluation_backend"]),
                         ("Coda83Pair", "triton", "standalone"))
        for c, (s, i, m) in zip(cfg["cases"], ev.CASES):
            self.assertEqual(c["case_id"], f"s{s}-p{i}-{m}")
            self.assertEqual(c["input_shape"], [[m, 5120], [8704, 5120]])
            self.assertEqual(c["dtype"], ["bfloat16"]*2)
            self.assertEqual(c["target_us"], 100.)
        path = self.root/"campaign.json"
        ev.put(path, cfg)
        with self.assertRaises(FileExistsError):
            ev.put(path, {})
        self.assertEqual(json.loads(path.read_bytes()), cfg)
        for anchor in (0., -1., float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "case"):
                ev.case(*ev.CASES[0], anchor)
        with self.assertRaisesRegex(ValueError, "case"):
            ev.case(17, 1, 2304, 130.)

    def test_refuse_wrong_campaign_mapping_or_calibration_before_loading(self):
        prep.sources(self.root)
        cfg = ev.campaign([ev.case(*entry, 130.) for entry in ev.CASES])
        files = self.root/"src"/"m64div"
        cfg["cases"].reverse()
        args = SimpleNamespace(stage="evaluate", campaign=self.root/"bad.json")
        ev.put(args.campaign, cfg)
        t = Mock()
        t.npu.device_count.return_value = 1
        capture = SimpleNamespace(physical=lambda rank: 3)
        with patch.dict(sys.modules, {"torch": t, "torch_npu": Mock(), "tw_capture": capture}), \
             patch.object(Path, "cwd", return_value=files), patch.object(ev, "load") as loader, \
             patch.dict(ev.os.environ, ASCEND_RT_VISIBLE_DEVICES="1"):
            with self.assertRaisesRegex(ValueError, "campaign cases"):
                ev.run(args)
            args.stage = "calibrate"
            with self.assertRaisesRegex(ValueError, "baseline only"):
                ev.run(args)
            ev.os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "0"
            with self.assertRaisesRegex(ValueError, "MAIN device mapping"):
                ev.run(args)
            loader.assert_not_called()


class Protocol(unittest.TestCase):
    def test_s38_all_rows_and_crossing_rows(self):
        scope = {"reference": tw_stream}
        exec(tri21_flow.LAYOUT, scope)
        cases = []
        for step, _, n, _ in ev.FRAMES:
            parts = ev.layout(n)
            perm, inverse = scope["permutations"](n, tri21_flow.width(n))
            self.assertEqual(sum(parts, []), perm)
            self.assertEqual([perm[i] for i in inverse], list(range(n)))
            for z in range(1, 12):
                if z*n % 12:
                    self.assertIn(z*n//12, parts[2])
            cases.extend((step, i, len(parts[i])) for i in (0, 2))
        self.assertEqual(tuple(cases), ((17, 0, 2304), (17, 2, 2576),
                                        (48, 0, 2688), (48, 2, 2346)))
        self.assertEqual(tuple(cases), ev.CASES)
        with self.assertRaisesRegex(ValueError, "S38 gather"):
            ev.layout(1024)

    def test_signed_zero_abi_and_nonfinite(self):
        # The host shim supplies 16-bit words only. No BF16 arithmetic.
        t = SimpleNamespace(bfloat16=np.uint16, int16=np.int16,
                            isfinite=lambda x: (x & 0x7f80) != 0x7f80)
        gold = np.array([0, 0x3f80], np.uint16)
        host = gold.copy()
        value = Mock(shape=gold.shape, dtype=gold.dtype, device=SimpleNamespace(type="npu"))
        value.detach.return_value.cpu.return_value.contiguous.return_value = host
        self.assertEqual(ev.compare(t, value, gold), 0)
        host[0] = 0x8000
        self.assertEqual(ev.compare(t, value, gold), 1)
        host[0] = 0x7fc0
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            ev.compare(t, value, gold)
        value.device.type = "cpu"
        with self.assertRaisesRegex(ValueError, "output contract"):
            ev.compare(t, value, gold)

    def test_timer_counts_and_invalid_intervals(self):
        t = Mock()
        event = t.npu.Event.return_value
        event.elapsed_time.return_value = 2.
        call = Mock(side_effect=range(39))
        with patch.object(ev.time, "perf_counter_ns", side_effect=range(0, 36000000, 2000000)):
            last, device, wall = ev.sample(t, call)
        self.assertEqual(last, 38)
        self.assertEqual(call.call_count, 3+9*4)
        self.assertEqual((device, wall), ([500.]*9, [500.]*9))
        self.assertEqual(t.npu.synchronize.call_count, 9)
        self.assertEqual(event.synchronize.call_count, 9)
        for bad in (0., -1., float("nan")):
            event.elapsed_time.return_value = bad
            with self.assertRaisesRegex(ValueError, "timer"):
                ev.sample(t, lambda: None)


if __name__ == "__main__":
    unittest.main()
