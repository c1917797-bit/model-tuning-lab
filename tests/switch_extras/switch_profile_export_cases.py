"""Reproduce clipped device work and equal-length local scheduler swaps on CPU."""

from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_ascend_profile as live
    import switch_ascend_profile_worker as backend
    import switch_ascend_probe_worker as probe


class Export(unittest.TestCase):
    def setUp(self):
        private = tempfile.TemporaryDirectory()
        self.addCleanup(private.cleanup)
        self.root = Path(private.name)
        self.path = self.root / "kernel_details.csv"
        self.windows = [
            dict(phase="prefill", start_ns=20, end_ns=40),
            dict(phase="decode", start_ns=120, end_ns=130),
        ]

    def rows(self, extra="", rank=0):
        self.path.write_text(
            "Device ID,Rank ID,Kernel Name,Kernel Type,Start Time(ns),Duration(ns)\n"
            f"0,{rank},MatMul,AI_CORE,30,1\n0,{rank},MatMul,AI_CORE,122,1\n" + extra,
            encoding="utf-8",
        )

    def test_device_can_match_while_rank_or_timestamp_does_not(self):
        for extra, rank in (
            ("", 7),
            ("0,0,MatMul,AI_CORE,10,140\n", 0),
            ("0,0,MatMul,AI_CORE,35,6\n", 0),
            ("0,0,MatMul,AI_CORE,119,4\n", 0),
        ):
            self.rows(extra, rank)
            # The legacy reader clipped the spanning row into both phases.
            self.assertTrue(live._export(self.root, 0, self.windows))
            with self.subTest(extra=extra, rank=rank), self.assertRaises(ValueError):
                live._export(self.root, 0, self.windows, local_rank=0)

    def test_real_clock_decimal_units_boundary_and_unrelated_activities(self):
        epoch = 1_798_645_000_000_000_000
        windows = [
            dict(w, start_ns=epoch + w["start_ns"], end_ns=epoch + w["end_ns"])
            for w in self.windows
        ]
        self.path.write_text(
            "Device ID,Rank ID,Name,Type,Start Time(us),Duration(us)\n"
            "1,0,MatMul,AI_CORE,1798645000000000.120,0.010\n"
            "1,0,MatMul,AI_CORE,1798645000000000.020,0.020\n"
            "1,0,MatMul,AI_CORE,1798645000000000.040,0.080\n"
            "1,0,Runtime,HOST,1798645000000000.000,0.200\n",
            encoding="utf-8",
        )
        self.assertTrue(live._export(self.root, 1, windows, local_rank=0))
        with self.assertRaises(ValueError):
            live._export(self.root, 1, windows, local_rank=1)

    def test_duplicate_identity_and_missing_measured_window(self):
        self.rows()
        raw = self.path.read_text().splitlines()
        for rows in (
            raw[:2],
            ["Device_id," + raw[0], *("0," + row for row in raw[1:])],
            [raw[0], raw[1], raw[2].replace("122,1", "122,0")],
        ):
            self.path.write_text("\n".join(rows))
            with self.assertRaises(ValueError):
                live._export(self.root, 0, self.windows, local_rank=0)


class Order(unittest.TestCase):
    def run_step(self, phase, order, *, cached=True):
        # The count mapping below is deliberately opposite to the approved order.
        prompts = {"z": [1, 2], "a": [3, 4]}
        new = phase == "prefill"
        rows = [NS(req_id=k, prompt_token_ids=prompts[k], num_computed_tokens=0) for k in order]
        schedule = NS(
            scheduled_new_reqs=rows if new else [],
            num_scheduled_tokens=dict.fromkeys(reversed(prompts), 2 if new else 1),
            total_num_scheduled_tokens=4 if new else 2,
            scheduled_spec_decode_tokens={},
        )
        if cached:
            schedule.scheduled_cached_reqs = NS(req_ids=[] if new else order)
        # Use the deployed wrapper and scheduler parser, without any device imports.
        local = backend._Local.__new__(backend._Local)
        local.inputs = {k: backend.digest(v) for k, v in prompts.items()}
        local.prompts = list(local.inputs.values())
        local.requests = set(prompts)
        local.bind_order = True
        local.target = NS()
        local.sample_original = local.sample_wrapper = local.window = None
        local.armed = (phase, 1)
        local.npu = NS(synchronize=lambda: None)
        local.original = lambda *a: True
        local.rank = dict(replica=0, device=0)
        local.shared = {}
        local.clock = "clock"
        local.install()
        clock = NS(time_ns=time.perf_counter_ns, perf_counter_ns=time.perf_counter_ns)
        with (
            patch.dict(sys.modules, switch_ascend_probe_worker=probe),
            patch.object(backend, "time", clock),
        ):
            local.target.execute_model(schedule)
        return local.scheduled

    def test_order_is_the_scheduler_list_and_not_the_count_mapping(self):
        for phase in ("prefill", "decode"):
            with self.subTest(phase=phase), self.assertRaises(ValueError):
                self.run_step(phase, ["a", "z"])
            with self.subTest(phase=phase):
                self.assertEqual(self.run_step(phase, ["z", "a"]), ["z", "a"])
        with self.assertRaises(ValueError):
            self.run_step("decode", ["z", "a"], cached=False)
