"""Synthetic dependency and rank-correlation controls. No host or device tracing."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_attribution as a
    import switch_profile
finally:
    sys.path.pop(0)


class EventCases(unittest.TestCase):
    def setUp(self):
        self.profile = switch_profile.analyze(
            ROOT / "examples/switch_profile/compute", expected_ranks=4
        )
        self.sample = a.fixture(self.profile)

    def evaluate(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "events.json"
            path.write_text(json.dumps(self.sample))
            return a.attribute(self.profile, path)

    def test_dependency_chain(self):
        out = self.evaluate()
        self.assertEqual(a.attribute(self.profile, a.DEMO), out)
        self.assertEqual(out["critical_ns"], 166000)
        self.assertEqual(out["features"]["compute"], 0.625)
        self.assertEqual(out["features"]["communication"], 0)
        self.assertEqual(out["counts"]["communication"], 8)
        self.assertEqual(out["source_map"][0]["calls"], 8)
        self.assertEqual(out["source_map"][0]["critical_fraction"], 0.625)
        self.assertEqual(out["removable_chain_ns"], 86000)
        self.assertAlmostEqual(out["serial_speedup_ceiling"], 200 / 114)
        self.assertEqual(out["memory"]["peak_fraction"], 0.75)
        self.assertEqual(out["features"]["capacity"], 0)
        self.assertFalse(out["deployment_permitted"])

    def test_hotspot_cannot_point_to_docstring_or_other_call(self):
        for line in (1, 14, 15):
            self.sample["sources"][0]["line"] = line
            with self.subTest(line=line), self.assertRaisesRegex(ValueError, "silu_mul"):
                self.evaluate()

    def test_equal_branches_do_not_change_direction_with_event_names(self):
        self.sample["sources"] = []
        for key in ("a", "z"):
            self.sample["events"] = [
                dict(id=key, kind="compile", start_ns=0, end_ns=200000, deps=[]),
                dict(id="b", kind="launch", start_ns=0, end_ns=200000, deps=[]),
            ]
            result = self.evaluate()
            self.assertEqual(result["dominant"], "unknown")
            for kind in ("compile", "launch"):
                self.assertEqual(result["features"][kind], 0)
                self.assertEqual(result["critical_bounds"][kind]["max_ns"], 200000)
            self.assertEqual(result["removable_chain_ns"], 0)

    def test_host_label_cannot_give_operator_credit_for_an_alternative_path(self):
        self.sample["events"].append(
            dict(id="zz", kind="compile", start_ns=0, end_ns=166000, deps=[], label="silu_mul")
        )
        result = self.evaluate()
        self.assertEqual(result["dominant"], "unknown")
        site = result["source_map"][0]
        self.assertEqual(site["critical_fraction"], 0)
        self.assertEqual(site["critical_fraction_max"], 0.625)
        self.assertEqual(site["removable_ns"], 0)

    def test_only_one_unshadowed_silu_product_is_accepted(self):
        prefix = "import torch.nn.functional as fn\ndef gate(x, y):\n    return "
        gate = "fn.silu(x) * y"
        with tempfile.TemporaryDirectory() as folder, patch.object(a, "ROOT", Path(folder)):
            path = Path(folder) / "gate.py"
            for text, accepted in (
                (prefix + gate, True),
                (prefix + "fn.silu(x) + y", False),
                (prefix + "y * fn.silu(x)", False),
                (prefix + gate + " + " + gate, False),
                (prefix + gate + "\ndef second(x, y):\n    return " + gate, False),
                (prefix.replace("x, y", "x, y, fn") + gate, False),
                (prefix.replace("torch.nn.functional", "vendor.nn.functional") + gate, False),
                (prefix + "fn.silu(x, inplace=True) * y", False),
                (prefix + "lambda: " + gate, False),
                (prefix + gate + " if use_gate else y", False),
                (
                    "import torch.nn.functional as fn\n\ndef gate(x=" + gate + "):\n    return x",
                    False,
                ),
                (prefix + "fn.silu(x) *", False),
            ):
                with self.subTest(text=text):
                    raw = text.encode("utf-8")
                    path.write_bytes(raw)
                    self.sample["sources"][0].update(
                        path=path.name, line=3, sha256=hashlib.sha256(raw).hexdigest()
                    )
                    if accepted:
                        self.assertEqual(self.evaluate()["source_map"][0]["line"], 3)
                    else:
                        with self.assertRaisesRegex(ValueError, "silu_mul"):
                            self.evaluate()

    def test_no_invented_host_or_capacity_cost(self):
        # A partial DAG can isolate capacity without claiming a complete operator site.
        self.sample["sources"] = []
        self.sample["events"] = [
            dict(id="f", deps=[], kind="compute", start_ns=0, end_ns=1000, label="silu_mul", rank=0)
        ]
        out = self.evaluate()
        self.assertEqual(out["dominant"], "unknown")
        for field in ("queue", "launch", "compile", "capacity"):
            self.assertEqual(out["features"][field], 0)
        self.sample["events"].append(
            dict(
                id="oom",
                kind="capacity",
                rank=0,
                deps=["f"],
                start_ns=1000,
                end_ns=190000,
                requested_bytes=1,
            )
        )
        with self.assertRaisesRegex(ValueError, "capacity"):
            self.evaluate()
        self.sample["events"][-1]["requested_bytes"] = 30 * 1024**3
        # A peak at another instant is not evidence that the allocation was blocked.
        with self.assertRaisesRegex(ValueError, "capacity"):
            self.evaluate()
        from switch_rewrite_allocation_cases import make_wait

        block = self.sample["events"][-1]
        block["allocation"] = make_wait(
            block, "c", live=43 * 1024**3, requested=30 * 1024**3, released=30 * 1024**3
        )
        with self.assertRaisesRegex(ValueError, "consumer"):
            self.evaluate()
        self.sample["events"].append(
            dict(
                id="c",
                kind="compute",
                rank=0,
                label="silu_mul",
                deps=["oom"],
                start_ns=190001,
                end_ns=195000,
            )
        )
        self.assertEqual(self.evaluate()["dominant"], "capacity")
        self.sample["events"][-1]["deps"] = []
        with self.assertRaisesRegex(ValueError, "consumer"):
            self.evaluate()

    def test_rank_tail_and_missing_rank(self):
        events = self.sample["events"]
        for e in events:
            if e.get("collective") and e["rank"] != 1:
                e["start_ns"] += 2000
        result = self.evaluate()["rank_tail"]
        self.assertEqual(result["duration_spread_us"]["p95"], 2)
        self.assertEqual(result["uniquely_slowest_count"], [0, 2, 0, 0])
        next(e for e in events if e.get("collective"))["collective"] = "stray"
        with self.assertRaisesRegex(ValueError, "collective"):
            self.evaluate()

    def test_drift_and_invalid_edges(self):
        for section, key, value in (
            ("top", "profile_sha256", "0" * 64),
            ("top", "clock", "independent"),
            ("source", "sha256", "0" * 64),
            ("source", "line", -1),
            ("source", "shape", [32, 64]),
            ("source", "path", "../input.py"),
            ("event", "deps", ["q"]),
            ("event", "id", "send"),
            ("event", "deps", ["missing"]),
        ):
            self.sample = a.fixture(self.profile)
            row = dict(
                top=self.sample, source=self.sample["sources"][0], event=self.sample["events"][0]
            )[section]
            row[key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.evaluate()

    def test_excess_duration(self):
        event = next(e for e in self.sample["events"] if e["id"] == "f0")
        event["end_ns"] += 1000
        with self.assertRaisesRegex(ValueError, "task time"):
            self.evaluate()
