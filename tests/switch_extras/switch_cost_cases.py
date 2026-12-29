"""Temporary effort observations exercise pricing, not measured development savings."""

from copy import deepcopy
from datetime import date
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/switch_graph"
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_cost as cost
    import switch_graph
    from switch_trial import digest
finally:
    sys.path.pop(0)


class Clock(date):
    @classmethod
    def today(cls):
        return cls(2026, 12, 29)


class EffortTests(unittest.TestCase):
    def setUp(self):
        clock = patch.object(cost, "date", Clock)
        clock.start()
        self.addCleanup(clock.stop)
        self.base = json.loads((EXAMPLE / "catalog.json").read_text())
        self.bundle = dict(
            schema="switch-effort/v1",
            catalog_sha256=digest(self.base),
            before="2026-12-29",
            observations=[],
            reviews={},
        )

    def add(self, terms, total, task, **updates):
        name = "row" + str(len(self.bundle["observations"]))
        row = dict(
            id=name,
            task=task,
            author="analyst",
            completed_on="2026-12-21",
            catalog_sha256=digest(self.base),
            evidence_sha256=digest(name),
            terms=terms,
            basis="standalone" if len(terms) == 1 else "incremental",
            hours={k: total / 4 for k in cost.PHASES},
            total_hours=total,
        )
        row.update(updates)
        self.bundle["observations"].append(row)
        self.bundle["reviews"][name] = dict(
            state="adopted",
            reviewer="peer",
            reviewed_on="2026-12-22",
            review_by="2027-01-01",
            sha256=digest(row),
        )
        return row

    def solve(self, catalog):
        return switch_graph.analyze(EXAMPLE / "modeling.py", catalog)["plan"]

    def test_exact_cover_flips_and_original_is_preserved(self):
        self.add(["fuse"], 2, "dev")
        self.add(["down", "fuse"], 1.25, "link")
        original = deepcopy(self.base)
        old = self.solve(self.base)
        self.assertIn("fuse@n3", old["selected"])
        self.assertEqual(old["cost"], 4.25)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "effort.json"
            path.write_text(json.dumps(self.bundle))
            result = cost.calibrate(EXAMPLE / "catalog.json", path)
        self.assertEqual(original, self.base)
        self.assertEqual(result["effort_sha256"], digest(self.bundle))
        self.assertEqual([x["calibrated_hours"] for x in result["changes"]], [0.75, 1.5])
        self.assertEqual(result["catalog"]["interactions"], [["fuse", "down", 0.75]])
        new = self.solve(result["catalog"])
        self.assertEqual(new["cost"], 5.0)
        self.assertNotIn("fuse@n3", new["selected"])
        self.assertFalse(result["deployment_permitted"])

    def test_sparse_backoff_and_robust_total(self):
        self.assertEqual(cost.calibrate(self.base)["catalog"], self.base)
        for i, hours in enumerate([1.0, 1.5, 80.0]):
            self.add(["gate"], hours, "job-" + str(i))
        result = cost.calibrate(self.base, self.bundle)
        self.assertEqual(result["changes"][0]["median_hours"], 1.5)
        self.assertEqual(result["catalog"]["options"]["gate"]["cost"], 1.375)
        skipped = cost.calibrate(self.base, self.bundle, before="2026-12-22")
        self.assertEqual(len(skipped["excluded"]), 3)
        self.assertEqual(skipped["catalog"], self.base)

    def test_review_states_and_exclusive_pairs(self):
        self.base["interactions"].append(["scale", "down", None])
        self.bundle["catalog_sha256"] = digest(self.base)
        for i in range(4):
            self.add(["gate"], 4, "task" + str(i))
        self.bundle["reviews"]["row0"]["state"] = "pending"
        self.bundle["reviews"]["row1"]["review_by"] = "2026-12-23"
        self.bundle["reviews"].pop("row2")
        report = cost.calibrate(self.base, self.bundle)
        self.assertEqual(
            [r["reason"] for r in report["excluded"]], ["pending", "expired", "unreviewed"]
        )
        self.assertEqual(report["catalog"]["interactions"], self.base["interactions"])
        self.add(["down", "scale"], 5, "invalid")
        with self.assertRaisesRegex(ValueError, "exclusive"):
            cost.calibrate(self.base, self.bundle)

    def test_deduplicate_reversed_interaction_and_raw_evidence(self):
        first = self.add(["down", "fuse"], 2, "run")
        self.add(["fuse", "down"], 3, "run")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            cost.calibrate(self.base, self.bundle)
        self.bundle["observations"].pop()
        self.add(["activate"], 1, "other", evidence_sha256=first["evidence_sha256"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            cost.calibrate(self.base, self.bundle)

    def test_untrusted_or_invalid_observations(self):
        self.add(["gate"], 1.0, "one")
        for field, value in (
            ("basis", "incremental"),
            ("total_hours", -1),
            ("terms", ["unknown"]),
            ("total_hours", 2),
            ("hours", {}),
            ("evidence_sha256", "bad"),
            ("catalog_sha256", "a" * 64),
            ("author", "peer"),
        ):
            data = deepcopy(self.bundle)
            obs = data["observations"][0]
            obs[field] = value
            data["reviews"]["row0"]["sha256"] = digest(obs)
            with self.subTest(field=field), self.assertRaises(ValueError):
                cost.calibrate(self.base, data)
        for invalid in (True, float("inf"), float("nan")):
            data = deepcopy(self.bundle)
            data["observations"][0]["hours"]["compile"] = invalid
            with self.assertRaises(ValueError):
                cost.calibrate(self.base, data)
        self.bundle["observations"][0]["author"] = "unaudited-change"
        with self.assertRaisesRegex(ValueError, "reviewed evidence changed"):
            cost.calibrate(self.base, self.bundle)
        with self.assertRaisesRegex(ValueError, "catalog drift"):
            cost.calibrate(dict(self.base, dtype="float16"), self.bundle)
