"""Runtime Python/ATen call sites on CPU. Device names below are isolated format checks."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import json
from pathlib import Path
import sys
import unittest

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_cpu
    from switch_rewrite_host_capture import Recorder
    from switch_rewrite_site_capture import SiteRecorder
finally:
    sys.path.pop(0)


gate = switch_cpu.baseline_gate


def _pair(dtype=torch.float32):
    left = torch.arange(24, device="cpu", dtype=dtype).view(3, 8)
    return left, torch.ones_like(left)


def _observe(rec, sites, a, b):
    with rec.span("launch") as launch:
        with sites.observe(launch, gate):
            output = gate(a, b)
    return launch, output


class RuntimeSites(unittest.TestCase):
    def test_internal_projection_differs_from_outer_input_and_matches_bound_instance(self):
        sys.path.insert(0, str(ROOT))
        try:
            from examples.switch_graph.modeling import GatedBlock
        finally:
            sys.path.pop(0)
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.random.default_generator.manual_seed(7)
            with torch.device("cpu"):
                model = GatedBlock().eval()
                other = GatedBlock().eval()
            x = torch.arange(24, device="cpu", dtype=torch.float32).view(3, 8)
            native = model(x)
            rec = Recorder(0, 1)
            sites = SiteRecorder(rec, enabled=True)
            with rec.span("launch") as launch:
                with sites.observe(launch, model.forward):
                    actual = model(x)
            self.assertTrue(torch.equal(actual, native))
            (row,) = sites.observations()
            self.assertEqual(row["shape"], [3, 64])
            self.assertEqual(row["line"], 16)
            with self.assertRaisesRegex(ValueError, "bound object"):
                with rec.span("launch") as launch:
                    with sites.observe(launch, model.forward):
                        other(x)

    def test_real_call_line_shapes_clock_and_no_implicit_device(self):
        for dtype in (torch.float32, torch.bfloat16):
            rec = Recorder(0, 1)
            sites = SiteRecorder(rec, enabled=True)
            file = Path(gate.__code__.co_filename)
            pin = hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            sites.prepare(gate, expected_sha256=pin)
            a, b = _pair(dtype)
            with torch.inference_mode():
                launch, actual = _observe(rec, sites, a, b)
                self.assertTrue(torch.equal(actual, gate(a, b)))
            rec.finish(0, deps=[launch])
            host = rec.export({})
            (row,) = sites.observations()
            self.assertEqual(row["sha256"], pin)
            self.assertEqual(row["line"], inspect.getsourcelines(gate)[1] + 1)
            self.assertEqual(row["label"], "silu_mul")
            self.assertEqual(row["shape"], [3, 8])
            self.assertEqual(row["dtype"], str(dtype).split(".")[-1])
            span = host["host"][0]
            self.assertLessEqual(span["start_ns"], row["observed_ns"])
            self.assertLess(row["observed_ns"], span["end_ns"])
            self.assertNotIn("device_ids", row)
            self.assertNotIn(file.name, json.dumps(row))
            with self.assertRaises(ValueError):
                sites.export(host)

    def test_separate_format_check_multiple_explicit_correlations(self):
        rec = Recorder(2, 1)
        sites = SiteRecorder(rec, enabled=True)
        launch, _ = _observe(rec, sites, *_pair())
        # No device activity is timed or asserted. Test only handle translation.
        a = rec.device("corr-a", deps=[launch])
        b = rec.device("corr-b", deps=[launch])
        sites.link(launch, [a, b])
        rec.finish(0, deps=[a, b])
        with self.assertRaises(ValueError):
            sites.export({})
        record = rec.export({"corr-b": (0, 73), "corr-a": (0, 25)})
        rows = sites.export(record)
        self.assertEqual(
            rows, [dict(sites.observations()[0], launch_id="h1", device_ids=["d0_25", "d0_73"])]
        )
        self.assertNotIn("corr-", json.dumps(rows))
        rows[0]["shape"][0] += 5
        self.assertEqual(sites.observations()[0]["shape"], [3, 8])

    def test_disabled_foreign_owner_and_exception_cleanup(self):
        rec = Recorder(0, 1)
        disabled = SiteRecorder(rec)
        a, b = _pair()
        original = _get_current_dispatch_mode()
        with disabled.observe(None, None):
            self.assertIs(_get_current_dispatch_mode(), original)
            gate(a, b)
        self.assertEqual(disabled.export({}), [])
        sites = SiteRecorder(rec, enabled=True)
        with self.assertRaisesRegex(RuntimeError, "worker"):
            with rec.span("launch") as launch:
                with sites.observe(launch, gate):
                    gate(a, b)
                    raise RuntimeError("worker")
        self.assertIs(_get_current_dispatch_mode(), original)
        with self.assertRaises(ValueError):
            sites.observations()
        self.assertTrue(torch.isfinite(gate(a, b)).all())

    def test_missing_ambiguous_misbound_and_broadcast_rejected(self):
        a, b = _pair()
        for case in ("no_call", "twice", "foreign", "broadcast", "dtype"):
            rec = Recorder(0, 1)
            sites = SiteRecorder(rec, enabled=True)
            fn = switch_cpu.step if case == "foreign" else gate
            with self.subTest(case=case), self.assertRaises(ValueError):
                with rec.span("launch") as launch:
                    with sites.observe(launch, fn):
                        if case == "broadcast":
                            gate(a, b[:1])
                        elif case == "dtype":
                            gate(a, b.double())
                        elif case != "no_call":
                            gate(a, b)
                            if case == "twice":
                                gate(a, b)
            self.assertIsNone(_get_current_dispatch_mode())

    def test_scoped_to_worker_and_current_launch(self):
        rec = Recorder(0, 1)
        sites = SiteRecorder(rec, enabled=True)
        a, b = _pair()
        with self.assertRaises(ValueError):
            sites.prepare(gate, expected_sha256="0" * 64)
        with rec.span("launch") as launch:
            with sites.observe(launch, gate):
                with ThreadPoolExecutor(max_workers=1) as pool:
                    self.assertIsNone(pool.submit(_get_current_dispatch_mode).result())
                    outside = pool.submit(gate, a, b).result()
                self.assertTrue(torch.equal(outside, gate(a, b)))
        self.assertEqual(len(sites.observations()), 1)
        with self.assertRaises(ValueError):
            with sites.observe(launch, gate):
                gate(a, b)
        rec = Recorder(0, 1)
        with self.assertRaises(ValueError):
            with rec.span("sync") as wrong:
                with SiteRecorder(rec, enabled=True).observe(wrong, gate):
                    gate(a, b)

    def test_wrong_launch_parent_and_duplicate_correlation_do_not_bind(self):
        rec = Recorder(0, 1)
        sites = SiteRecorder(rec, enabled=True)
        first, _ = _observe(rec, sites, *_pair())
        second, _ = _observe(rec, sites, *_pair())
        d = rec.device(100, deps=[second])
        e = rec.device(101, deps=[first])
        sites.link(first, [d])
        with self.assertRaises(ValueError):
            sites.link(second, [d])
        sites.link(second, [e])
        rec.finish(0, deps=[d, e])
        host = rec.export({100: (0, 1), 101: (0, 2)})
        with self.assertRaises(ValueError):
            sites.export(host)

    def test_ambiguous_parent_or_cross_rank_segments_rejected(self):
        for ambiguous in (False, True):
            rec = Recorder(0, 1)
            sites = SiteRecorder(rec, enabled=True)
            with rec.span("launch") as prior:
                sum(range(10))
            launch, _ = _observe(rec, sites, *_pair())
            a = rec.device(1, deps=[launch])
            b = rec.device(2, deps=[prior, launch] if ambiguous else [launch])
            rec.finish(0, deps=[a, b])
            sites.link(launch, [a, b])
            host = rec.export({1: (0, 0), 2: (0 if ambiguous else 1, 1)})
            with self.assertRaises(ValueError):
                sites.export(host)


if __name__ == "__main__":
    unittest.main()
