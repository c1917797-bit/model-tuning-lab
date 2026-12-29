"""Synthetic work intervals only. All inputs are local, temporary fixtures."""

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "scripts"), str(Path(__file__).parent)]
try:
    import switch_cost as cost
    import switch_onboarding
    import switch_transition_cases as fixtures
    from switch_transition import assess
    from switch_trial import digest
finally:
    del sys.path[:2]


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Onboarding(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.TransitionTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.case, self.old, self.new, self.catalog = (
            fixture.case,
            fixture.source,
            fixture.target,
            fixture.catalog,
        )
        self.catalog["options"]["existing"].update(mode="adapt", cost=1)
        self.catalog["options"]["other"].update(mode="adapt", cost=5)
        self.work = self.route()["integration_request"]
        self.start = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp()) * 10**9
        self.hour = 3600 * 10**9

    def route(self, **kw):
        return assess(self.case, self.old, self.new, self.catalog, **kw)

    def packet(self, name="row", offset=0, intervals=None, terms=None):
        work_text = json.dumps(
            dict(
                schema="switch-onboarding-work/v1",
                id=name,
                author="analyst",
                task="task-" + name,
                terms=terms or ["existing"],
                basis="incremental" if terms and len(terms) == 2 else "standalone",
                manifest_sha256=digest(self.work),
            )
        )
        start = self.start + offset
        if intervals is None:
            intervals = [
                dict(phase="development", start_ns=start, end_ns=start + 9 * self.hour),
                dict(
                    phase="integration",
                    start_ns=start + 10 * self.hour,
                    end_ns=start + 12 * self.hour,
                ),
            ]
        evidence_text = json.dumps(
            dict(
                schema="switch-active-effort/v1",
                kind="actual_human_work",
                workload_sha256=sha(work_text),
                intervals=intervals,
            )
        )
        events = [
            dict(event="start", ns=start, workload=sha(work_text), skill=digest("skill")),
            dict(event="first-pass", ns=start + 13 * self.hour, evidence=sha(evidence_text)),
        ]
        return dict(work_text=work_text, events=events, evidence_text=evidence_text)

    def proposal(self, *records):
        return switch_onboarding.propose(
            self.catalog, self.work, list(records), before="2025-01-06"
        )

    @staticmethod
    def adopt(data):
        for row in data["observations"]:
            data["reviews"][row["id"]] = dict(
                state="adopted",
                reviewer="peer",
                reviewed_on="2025-01-03",
                review_by="2025-01-10",
                sha256=digest(row),
            )
        return data

    def legacy(self, evidence):
        return self.adopt(
            dict(
                schema="switch-effort/v1",
                catalog_sha256=digest(self.catalog),
                before="2025-01-06",
                reviews={},
                observations=[
                    dict(
                        id="item",
                        task="job",
                        author="maker",
                        completed_on="2025-01-01",
                        catalog_sha256=digest(self.catalog),
                        evidence_sha256=evidence,
                        terms=["existing"],
                        basis="standalone",
                        hours=dict(development=11, compile=0, integration=0, rework=0),
                        total_hours=11,
                    )
                ],
            )
        )

    def test_expiry_uses_frozen_day_and_zero_proof_is_rejected(self):
        record = self.legacy(digest("original"))
        self.assertEqual(len(cost.calibrate(self.catalog, record)["changes"]), 1)
        with self.assertRaises(ValueError):
            cost.calibrate(self.catalog, self.legacy("0" * 64))
        self.assertEqual(self.route(implementation_effort=record)["action"], "reject")

    def test_explicit_human_time_flips_cover_only_after_review(self):
        data = self.proposal(self.packet())
        original = deepcopy(self.catalog)
        self.assertEqual(data["observations"][0]["total_hours"], 11)
        self.assertEqual(data["reviews"]["row"]["state"], "pending")
        pending = self.route(implementation_effort=data)
        self.assertEqual(pending["cost_hours"], 1)
        self.assertEqual(pending["request_sha256"], digest(self.work))
        self.adopt(data)
        frozen = self.route(implementation_effort=data, before="2025-01-03")
        self.assertEqual(frozen["request_sha256"], digest(self.work))
        result = self.route(implementation_effort=data)
        self.assertEqual(result["action"], "review_integration", result)
        self.assertEqual(result["cost_hours"], 5)
        self.assertEqual(result["selected"][0]["name"], "other")
        self.assertEqual(result["implementation_effort"]["changes"][0]["calibrated_hours"], 6)
        self.assertNotEqual(result["request_sha256"], digest(self.work))
        self.assertEqual(self.catalog, original)
        self.assertEqual(self.route()["integration_request"], self.work)
        rows = switch_onboarding.reviewed(self.catalog, data)
        self.assertEqual(rows[0]["manifest_sha256"], digest(self.work))
        self.assertEqual(rows[0]["total_hours"], 11)
        self.assertEqual(rows[0]["weight_index_sha256"], self.case["model"]["weight_index_sha256"])
        data["before"] = "2025-01-12"
        self.assertEqual(self.route(implementation_effort=data)["cost_hours"], 1)

    def test_append_replays_only_the_reviews_that_funded_the_prior_cover(self):
        data = self.adopt(self.proposal(self.packet()))
        prior = self.route(implementation_effort=data)["integration_request"]
        self.work = prior
        later = self.packet("later", 6 * 24 * self.hour, terms=["other"])
        merged = switch_onboarding.propose(
            self.catalog, prior, [later], existing=data, before="2025-01-09"
        )
        self.assertEqual(len(data["observations"]), 1)
        self.assertEqual(
            self.route(implementation_effort=merged, before="2025-01-06")["integration_request"],
            prior,
        )
        merged["reviews"]["later"].update(
            state="adopted", reviewer="peer", reviewed_on="2025-01-08", review_by="2025-01-10"
        )
        self.assertEqual(self.route(implementation_effort=merged)["cost_hours"], 6)
        for field in ("implementation_effort_sha256", "catalog_sha256"):
            self.work = dict(prior, **{field: digest("wrong history")})
            later = self.packet("later", 6 * 24 * self.hour, terms=["other"])
            with self.subTest(field=field), self.assertRaises(ValueError):
                switch_onboarding.propose(
                    self.catalog, self.work, [later], existing=data, before="2025-01-09"
                )

    def test_cli_writes_new_pending_only_and_rejects_duplicate_json(self):
        root = self.old.parent
        packet = self.packet()
        for key, text in (
            ("catalog", json.dumps(self.catalog)),
            ("request", json.dumps(self.work)),
            ("evidence", packet["evidence_text"]),
            ("job", packet["work_text"]),
            ("journal", "\n".join(map(json.dumps, packet["events"]))),
        ):
            (root / key).write_text(text, encoding="utf-8")
        out = root / "pending"
        cmd = [
            sys.executable,
            "-B",
            switch_onboarding.__file__,
            root / "catalog",
            root / "request",
            "--journal",
            root / "journal",
            "--workload",
            root / "job",
            "--evidence",
            root / "evidence",
            "--out",
            out,
            "--before",
            "2025-01-06",
        ]
        run = subprocess.run(cmd, capture_output=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(cost._load(out), self.proposal(packet))
        self.assertEqual(self.route(implementation_effort=out)["cost_hours"], 1)
        self.assertNotEqual(subprocess.run(cmd, capture_output=True, timeout=30).returncode, 0)
        text = out.read_text(encoding="utf8")
        out.write_text('{"before":"2025-01-06",' + text[1:], encoding="utf8")
        self.assertEqual(self.route(implementation_effort=out)["action"], "reject")

    def test_joint_plan_and_replay_bind_raw_bundle(self):
        root = self.old.parent
        bundle = self.adopt(self.proposal(self.packet()))
        for key, data in (("case", self.case), ("catalog", self.catalog), ("effort", bundle)):
            (root / key).write_text(json.dumps(data), encoding="utf-8")
        out = root / "output"
        cmd = [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            Path(switch_onboarding.__file__).with_name("switch_loop.py"),
            "joint",
            "plan",
            root / "case",
            "--source-config",
            self.old,
            "--target-config",
            self.new,
            "--implementations",
            root / "catalog",
            "--implementation-effort",
            root / "effort",
        ]
        for mode in ("--out", "--replay"):
            result = subprocess.run([*cmd, mode, out], capture_output=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["action"], "review_integration")
        self.assertEqual(cost._load(out / "transition.json")["cost_hours"], 5)
        bundle["reviews"]["row"]["state"] = "pending"
        (root / "effort").write_text(json.dumps(bundle), encoding="utf-8")
        replay = subprocess.run([*cmd, "--replay", out], capture_output=True, timeout=60)
        self.assertNotEqual(replay.returncode, 0)
        self.assertIn(b"drift", replay.stderr)

    def test_incremental_terms_are_separate_and_require_selected_implementations(self):
        with self.assertRaisesRegex(ValueError, "outside selected"):
            self.proposal(self.packet(terms=["other"]))
        options = self.catalog["options"]
        nodes = options["existing"]["covers"]
        options["existing"]["covers"] = nodes[:-1]
        options["second"] = dict(mode="adapt", cost=1, covers=nodes[-1:])
        self.catalog["interactions"] = [["existing", "second", 1]]
        self.work = self.route()["integration_request"]
        self.assertEqual(self.route()["cost_hours"], 3)
        data = self.adopt(self.proposal(self.packet(terms=["second", "existing"])))
        result = self.route(implementation_effort=data)
        self.assertEqual(result["cost_hours"], 5)
        self.assertEqual(
            result["implementation_effort"]["changes"][0]["terms"], ["existing", "second"]
        )

    def test_no_overlapping_or_estimated_human_time(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.proposal(self.packet(), self.packet("second", self.hour))
        for kind in ("estimated", "wall_clock", "actual_human_work"):
            packet = self.packet()
            evidence = json.loads(packet["evidence_text"])
            evidence["kind"] = kind
            if kind == "actual_human_work":
                evidence["intervals"][0]["start_ns"] -= 1
            packet["evidence_text"] = json.dumps(evidence)
            packet["events"][-1]["evidence"] = sha(packet["evidence_text"])
            with self.assertRaises(ValueError):
                self.proposal(packet)

    def test_self_referential_skill_synthetic_review_and_fake_request_are_rejected(self):
        packet = self.packet()
        packet["events"][0]["skill"] = packet["events"][0]["workload"]
        with self.subTest("skill"), self.assertRaises(ValueError):
            self.proposal(packet)
        bundle = self.adopt(self.proposal(self.packet()))
        bundle["reviews"]["row"]["synthetic"] = True
        with self.subTest("approval"):
            self.assertEqual(self.route(implementation_effort=bundle)["action"], "reject")
        self.work["synthetic"] = True
        with self.subTest("manifest"), self.assertRaises(ValueError):
            self.proposal(self.packet())

    def test_recomputed_review_cannot_hide_raw_drift_or_wrong_checkpoint(self):
        base = self.adopt(self.proposal(self.packet()))
        for mode in ("total", "raw", "unclosed", "time", "target", "review"):
            data = deepcopy(base)
            row = data["observations"][0]
            raw = data["journals"]["row"]
            if mode == "total":
                row["total_hours"] = 12
                row["hours"]["development"] = 10
            elif mode == "raw":
                raw["evidence_text"] += " "
            elif mode == "unclosed":
                raw["events"].insert(1, dict(event="allocate", ns=self.start, cards=1))
            elif mode == "time":
                raw["events"][-1]["ns"] = self.start - 1
            elif mode == "target":
                self.case["model"]["weight_index_sha256"] = digest("different")
            else:
                data["reviews"]["row"]["reviewer"] = row["author"]
            row["evidence_sha256"] = digest(raw)
            data["reviews"]["row"]["sha256"] = digest(row)
            with self.subTest(mode=mode):
                self.assertEqual(self.route(implementation_effort=data)["action"], "reject")
            self.case["model"]["weight_index_sha256"] = self.work["weight_index_sha256"]


if __name__ == "__main__":
    unittest.main()
