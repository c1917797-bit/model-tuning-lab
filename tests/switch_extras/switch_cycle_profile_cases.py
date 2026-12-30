"""Synthetic, explicitly marked raw msprof-family files. No device or profiler imports."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_cycle_profile as cycle
    import switch_reprofile as rp
    from switch_trial import digest


IDENTITY = digest("fixture runtime")
CLOCK = digest("fixture common clock")


class Worker:
    def __init__(self, owner, rank):
        self.owner, self.rank = owner, rank
        self.activation = digest(["worker", owner.run, rank])
        self.fault = owner.fault if rank == 0 else None
        self.profiling = self.closed = self.stopped = False
        self.windows = []

    def state(self):
        return dict(
            run_id=self.owner.run,
            rank=self.rank,
            device=self.rank,
            identity_sha256=IDENTITY,
            treatment_sha256=digest(self.owner.cfg),
            clock_sha256=digest("other clock") if self.fault == "clock" else CLOCK,
            activation_sha256=self.activation,
            profiling=self.profiling,
        )

    def start_capture(self, folder):
        self.folder = folder
        self.profiling = True
        if self.fault == "partial":
            raise RuntimeError("half-open exporter")

    def read_window(self, index):
        return self.window

    def capture_step(self):
        self.windows.append(self.window)
        if self.fault == "advance":
            raise RuntimeError("step failed")

    def stop_capture(self):
        self.stopped = True
        self.profiling = False
        if self.fault == "export":
            raise RuntimeError("export failed")
        path = self.folder / "kernel_details.csv"
        lines = ["Device,Name,Type,Start(ns),End(ns),synthetic"]
        for w in self.windows:
            op = (
                "AllReduce,HCCL"
                if self.owner.run == "after" and w["phase"] == "decode"
                else "MatMul,AI_CORE"
            )
            t = w["start_ns"]
            lines.append(f"{self.rank},{op},{t},{t + 8000},true")
        path.write_text("\n".join(lines))
        return dict(
            run_id=self.owner.run,
            rank=self.rank,
            activation_sha256=self.activation,
            closed=True,
            csv_sha256=digest(42) if self.fault == "file" else rp.profile._sha(path),
        )

    def release(self):
        self.closed = True
        if self.fault == "release":
            raise RuntimeError("worker failed to release")
        return dict(
            run_id=self.owner.run,
            activation_sha256=self.activation,
            released=True,
            release_sha256=digest(["exit", self.activation]),
        )


class Session:
    def __init__(self, run, cfg, fault=None):
        self.run, self.cfg, self.fault = run, cfg, fault
        self.members = [Worker(self, i) for i in range(cfg["tp"] * cfg["dp"] * cfg["pp"])]
        self.closed = False

    def launch(self):
        if self.fault == "settings":
            self.cfg["batch"] += 1

    def state(self):
        return dict(
            run_id=self.run,
            identity_sha256=IDENTITY,
            clock_sha256=CLOCK,
            settings=self.cfg,
            released=False,
        )

    def workers(self):
        return self.members

    def step(self, run, phase, index):
        if self.fault == "drift" and phase == "decode":
            self.cfg["batch"] += 1
        for w in self.members:
            start = (0 if run == "before" else 1_000_000) + index * 20_000 + w.rank * 50
            if w.fault == "late" and phase == "decode":
                start += 12_000
            pin = digest("prior") if w.fault == "prior" and phase == "prefill" else w.activation
            w.window = dict(
                run_id=run,
                rank=w.rank,
                device=w.rank,
                start_ns=start,
                end_ns=start + 10_000,
                phase=phase,
                tokens=16 if phase == "decode" else 128,
                step=index,
                clock_sha256=CLOCK,
                activation_sha256=pin,
            )

    def release(self):
        self.closed = True
        return dict(run_id=self.run, released=True, release_sha256=digest(["exit", self.run]))


class CycleProfile(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def collect(self, run, fault=None):
        self.logs = []

        def open_session(name, settings):
            self.owner = Session(name, settings, fault)
            return self.owner

        callbacks = cycle.bind(
            open_session,
            run_id=run,
            expected_ranks=2,
            identity_sha256=IDENTITY,
            journal=self.logs.append,
        )
        cfg = dict(tp=2, dp=1, pp=1, batch=4 if run == "before" else 5)
        with callbacks["profile_activation"](cfg) as proof:
            self.assertFalse(proof["released"])
            options = dict(
                step=callbacks["profile_step"],
                capture=callbacks["profile_capture"],
                run_id=run,
                identity_sha256=IDENTITY,
                treatment_sha256=digest(cfg),
            )
            if run == "after":
                report = rp.reprofile(self.root / "before", self.root / run, **options)
            else:
                report = rp.collect(
                    self.root / run, expected_ranks=2, warmup=1, prefill=1, decode=2, **options
                )
        self.assertTrue(proof["released"])
        return report

    def test_existing_analyzer_replays_both_raw_exports_and_detects_shift(self):
        report = self.collect("before")
        self.assertEqual(report["status"], "collected", report)
        self.assertEqual(report, rp._read(self.root / "before"))
        self.assertEqual(len(set(report["raw_sha256"])), 2)
        pair = self.collect("after")
        self.assertEqual(pair["status"], "compared", pair)
        self.assertTrue(pair["synthetic"])
        self.assertTrue(pair["phases"]["decode"]["shifted"])
        self.assertFalse(pair["phases"]["prefill"]["shifted"])
        self.assertTrue(all(w.closed and w.stopped for w in self.owner.members))

    def test_four_rank_joint_trial_binds_selected_treatment(self):
        import switch_joint_cases as fixtures

        h = fixtures.Decisions()
        h.setUp()
        self.addCleanup(h.doCleanups)
        h.case["evidence"] = {}
        joint = fixtures.joint
        cfg = joint.activation_settings(h.case, h.case["baseline"])
        baseline = h.root / "before"

        def callbacks(run):
            return cycle.bind(Session, run_id=run, expected_ranks=4, identity_sha256=IDENTITY)

        cb = callbacks("before")
        with cb["profile_activation"](cfg):
            h.profile = rp.collect(
                baseline,
                run_id="before",
                expected_ranks=4,
                identity_sha256=IDENTITY,
                treatment_sha256=digest(cfg),
                step=cb["profile_step"],
                capture=cb["profile_capture"],
                warmup=1,
                prefill=1,
                decode=2,
            )["profile"]
        h.policy.update(
            runtime_sha256=IDENTITY,
            case_sha256=digest(h.case),
            profile_sha256=h.profile["evidence_sha256"],
        )
        # Stub only the separate screening measurements. Run the real planner,
        # lifecycle, after-capture, raw comparison and updated decision.
        with patch.object(joint.evidence, "collect", side_effect=lambda *a, **k: h.simulate(a[2])):
            result = joint.trial(
                h.case,
                h.policy,
                h.profile,
                baseline,
                h.root / "round",
                history=[],
                references=h.ref,
                activate=None,
                stream=None,
                run_id="after",
                root=h.root,
                **callbacks("after"),
            )
        self.assertTrue(result["comparison"]["synthetic"])
        self.assertTrue(result["comparison"]["shifted"])
        after = rp._read(h.root / "round" / "after")
        treatment = joint.activation_settings(h.case, result["requests"][-1]["treatment"])
        self.assertEqual(after["plan"]["treatment_sha256"], digest(treatment))

    def test_incomplete_capture_closes_all_open_exporters_and_every_worker(self):
        for fault in ("partial", "advance", "drift", "late", "prior", "export", "file"):
            with self.subTest(fault=fault):
                result = self.collect(fault, fault)
                self.assertEqual(result["status"], "failed")
                self.assertTrue(self.owner.closed)
                for worker in self.owner.members:
                    self.assertTrue(worker.closed)
                    if hasattr(worker, "folder"):
                        self.assertTrue(worker.stopped)

    def test_wrong_identity_or_failed_worker_release_blocks_acceptance(self):
        for fault in ("clock", "settings", "release"):
            with self.subTest(fault=fault):
                with self.assertRaises((ValueError, RuntimeError)):
                    self.collect(fault, fault)
                self.assertTrue(self.owner.closed and all(w.closed for w in self.owner.members))
                self.assertEqual(len(self.logs[0]["releases"]), 3)


if __name__ == "__main__":
    unittest.main()
