"""Synthetic local CSVs only. No device discovery or execution."""

import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from switch_arrival_steps_cases import example

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_arrival_devices as devices
    import switch_arrival_steps as steps
    import switch_rewrite_clock as clock
    import switch_rewrite_host as host
    from switch_trial import digest


def export(root, batch, tag, kind="compute", *, pad_ns=None):
    """Write one synthetic multi-rank CSV under the test's temporary root."""
    op, task = {
        "compute": ("MatMul", "AI_CORE"),
        "comm": ("HcclAllReduce", "HCCL"),
        "dma": ("Memcpy", "SDMA"),
    }[kind]
    pin = digest([batch["sample_id"], tag, kind])
    path = root / f"kernel_details_{pin}.csv"
    end = max(
        round((r["arrival_ms"] + r["end_ms"]) * 1e6) for rows in batch["requests"] for r in rows
    )
    links, clocks = [], []
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "Device_id",
                "Kernel Name",
                "Kernel Type",
                "Start Time(ns)",
                "Duration(ns)",
                "Synthetic",
                "Capture ID",
            ]
        )
        for worker in batch["arrival_steps"]["ranks"]:
            r = worker["rank"]
            links.append(dict(rank=r, device=r, idle=not worker["steps"]))
            offset = (r + 1) * 10**12
            clocks.append(
                dict(
                    schema=clock.SCHEMA,
                    max_drift_ppm=0,
                    anchors=[dict(host_ns=t, device_ns=t + offset, error_ns=0) for t in (0, end)],
                )
            )
            for step in worker["steps"]:
                width = step["end_ns"] - step["start_ns"]
                pad = width // 4 if pad_ns is None else pad_ns
                start = offset + step["start_ns"] + pad
                writer.writerow([r, op, task, start, width - 2 * pad, "true", batch["sample_id"]])
    return [
        dict(path=path.name, devices=links, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    ], clocks


class ArrivalDevices(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        case, cfg, self.batch = example()
        steps.verify(case, cfg, self.batch)
        self.ranks = self.batch["arrival_steps"]["ranks"]
        self.files, self.clocks = export(self.root, self.batch, "baseline")

    def align(self, synthetic=True):
        return devices.align(self.batch, self.files, self.clocks, self.root, synthetic=synthetic)

    def edit(self, mutate):
        rec = self.files[0]
        path = self.root / rec["path"]
        with path.open(encoding="utf-8", newline="") as stream:
            header, *rows = csv.reader(stream)
        mutate(rows)
        with path.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows([header, *rows])
        rec["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    def test_device_nodes_bind_physical_windows_and_host_ids(self):
        # Ranks 8..11 are explicitly idle throughout the arm.
        windows = {
            (r["rank"], i): (w["start_ns"], w["end_ns"], 1)
            for r in self.ranks
            for i, w in enumerate(r["steps"])
        }
        for kind, expected, label in (
            ("compute", "compute", "matmul"),
            ("comm", "communication", "allreduce"),
            ("dma", "memory", "memcpy"),
        ):
            self.files, self.clocks = export(self.root, self.batch, "test", kind)
            events = self.align()
            self.assertEqual(len(events), len(windows))
            self.assertEqual(
                events[0],
                dict(
                    id="d0_0",
                    rank=0,
                    step=0,
                    kind=expected,
                    label=label,
                    start_ns=10225000,
                    end_ns=10275000,
                    error_ns=0,
                ),
            )
            self.assertEqual(events[-1]["rank"], 7)
            proof = dict(
                host=[dict(id="h1", kind="launch", thread=0, start_ns=0, end_ns=1, deps=[])],
                device_deps={e["id"]: ["h1"] for e in events},
            )
            _, _, owners = host._events(proof, events, windows, 0, 25100000)
            self.assertEqual(owners, {f"d{r}_{i}": (r, i) for r, i in windows})

    def test_indices_use_sorted_device_order_and_only_canonical_labels(self):
        def extra(rows):
            task = rows[0].copy()
            task[1:5] = ["private_kernel_name", "AI_CORE", str(int(task[3]) - 10), "5"]
            rows.append(task)

        self.edit(extra)
        events = self.align()
        self.assertNotIn("private_kernel_name", json.dumps(events))
        self.assertEqual(
            [(e["id"], e["step"]) for e in events[:3]], [("d0_0", 0), ("d0_1", 0), ("d0_2", 1)]
        )

    def test_reject_incomplete_or_extra_work(self):
        for index, mutate in enumerate(
            (
                lambda rows: rows.pop(0),
                lambda rows: rows.append([*rows[0][:3], str(10**12 + 1), *rows[0][4:]]),
                lambda rows: rows.append([*rows[0][:3], str(10**12 + 30000000), *rows[0][4:]]),
                lambda rows: rows.append(["8", *rows[0][1:]]),
            )
        ):
            self.files, self.clocks = export(self.root, self.batch, index)
            self.edit(mutate)
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.align()

    def test_full_clock_span_required_also_on_idle_workers(self):
        self.clocks[0]["event_error_ns"] = 25
        self.assertEqual(self.align()[0]["error_ns"], 25)
        self.clocks[0]["event_error_ns"] = 25001
        with self.assertRaises(ValueError):
            self.align()
        for rank, anchor, shift in ((0, 0, 1), (7, 1, -1), (11, 0, 1), (11, 1, -1)):
            self.files, self.clocks = export(self.root, self.batch, [rank, anchor])
            row = self.clocks[rank]["anchors"][anchor]
            row["host_ns"] += shift
            row["device_ns"] += shift
            with (
                self.subTest(rank=rank, anchor=anchor),
                self.assertRaisesRegex(ValueError, "cover"),
            ):
                self.align()
        self.files, self.clocks = export(self.root, self.batch, "anchor uncertainty")
        for row in self.clocks[0]["anchors"]:
            row["error_ns"] = 1
        with self.assertRaisesRegex(ValueError, "cover"):
            self.align()

    def test_rank_device_scope_and_content_guards(self):
        for scope in (False, 1):
            with self.assertRaises(ValueError):
                self.align(scope)
        for index, mutation in enumerate(
            (
                lambda links: links.pop(),
                lambda links: links[8].update(idle=False),
                lambda links: links[0].update(idle=True),
                lambda links: links[0].update(device=1),
                lambda links: links[0].update(rank=1),
                lambda links: (links[0].update(rank=1), links[1].update(rank=0)),
                lambda links: self.clocks.pop(),
                lambda links: self.files[0].update(sha256=digest("stale")),
            )
        ):
            self.files, self.clocks = export(self.root, self.batch, index)
            mutation(self.files[0]["devices"])
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.align()
        self.files, self.clocks = export(self.root, self.batch, "before drift")
        self.batch["sample_id"] = digest("new sample")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.align()


if __name__ == "__main__":
    unittest.main()
