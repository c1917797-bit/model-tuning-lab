"""Regression controls against real records, plus a CPU plugin lifecycle exercise."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from test_validate_monkeypatch_package import TEMPLATE, launcher_env, bash_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import replay_skill_workflows as flow
finally:
    sys.path.pop(0)


class RealRecords(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = flow.load()

    def setUp(self):
        self.d = deepcopy(self.data)

    def test_scoped_replays(self):
        results = flow.replay(self.d)
        self.assertEqual(len(results), 16)
        self.assertFalse(results["paper-to-ascend"]["deployment"])
        self.assertEqual(results["ascend-performance-optimization"]["classification"], "partial_component")
        self.assertEqual(results["ascend-benchmark-evidence"]["guards"], 1006)
        self.assertEqual(results["ascend-model-quality-evaluation"]["heat_proofs"], 134)
        self.assertEqual(results["mst-experience-ingestion"]["integrated_files"], 6)

    def test_no_source_pooling(self):
        self.d["gsm"]["source_commit"] = self.d["initial"]["scope"]["source_commit"]
        with self.assertRaisesRegex(ValueError, "source_commit"):
            flow.environment(self.d)

    def test_rank_is_not_a_replica(self):
        self.d["architecture"] = self.d["architecture"].replace("One TP4 instance", "Four replicas")
        with self.assertRaisesRegex(ValueError, "replica"):
            flow.architecture(self.d)

    def test_entrypoint_hash(self):
        self.d["manifest"]["treatment"]["patch_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "binding"):
            flow.source_map(self.d)

    def test_relabelled_incomplete_output(self):
        self.d["quality"] = self.d["quality"].replace("73/70/76", "73/69/76")
        with self.assertRaisesRegex(ValueError, "denominators"):
            flow.quality(self.d)

    def test_net_loss_is_not_a_question_count(self):
        self.d["questions"] = self.d["questions"].replace("23次对→错", "8次对→错")
        with self.assertRaisesRegex(ValueError, "accounting"):
            flow.quality(self.d)

    def test_mixed_order(self):
        self.d["plan"] = self.d["plan"].replace("hypic-only/repeat2", "no-cache/repeat2")
        with self.assertRaisesRegex(ValueError, "arm order"):
            flow.performance(self.d)

    def test_performance_summary_must_match_rounds(self):
        self.d["lessons"]["outcomes"]["performance"]["ttft_p95_median_reduction_pct"] = 50
        with self.assertRaisesRegex(ValueError, "median disagreement"):
            flow.performance(self.d)

    def test_missing_failed_capture(self):
        self.d["prof"]["attempts"].pop(0)
        with self.assertRaisesRegex(ValueError, "missing attempt"):
            flow.profiling(self.d)

    def test_rank_swap_or_bad_timestamp(self):
        for field, value in (("rank", 3), ("gap_end_ns", "0")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                data = deepcopy(self.d)
                data["gap"]["rows"][0][field] = value
                flow.profiling(data)

    def test_release_does_not_mean_idle(self):
        receipt = self.d["ops"]["audit"]
        audit = json.loads(receipt["stdout"])
        audit["foreign_observations"] = []
        receipt["stdout"] = json.dumps(audit)
        with self.assertRaisesRegex(ValueError, "ownership"):
            flow.isolation(self.d)

    def test_canary_matched_wrong_answer(self):
        result = flow.canary(self.d)
        self.assertEqual(result["enabled"], result["disabled"])
        self.assertNotEqual(result["enabled"], result["reference"])
        self.assertFalse(result["scale"])
        self.d["off"] = self.d["off"].replace("target hot proof |0", "target hot proof |1")
        with self.assertRaisesRegex(ValueError, "treatment"):
            flow.canary(self.d)

    def test_change_cannot_be_its_own_control(self):
        trial = self.d["decision"]
        trial["screen_20261007"]["artifacts"]["performance_sha256"] = trial["baseline_reuse"]["run1_sha256"]
        with self.assertRaisesRegex(ValueError, "distinct measurements"):
            flow.optimization(self.d)

    def test_rollback_boundary(self):
        self.d["native"]["phases"].remove("uninstalled")
        with self.assertRaisesRegex(ValueError, "lifecycle"):
            flow.lifecycle(self.d, flow.canary(self.d), flow.isolation(self.d))

    def test_stale_handoff(self):
        self.d["after"]["next_action"] = self.d["before"]["next_action"]
        with self.assertRaisesRegex(ValueError, "stale"):
            flow.iteration(self.d)

    def test_lost_repair(self):
        self.d["repairs"]["lessons"].pop()
        with self.assertRaisesRegex(ValueError, "missing recorded repair"):
            flow.learning(self.d)


class WorkerLifecycle(unittest.TestCase):
    def test_default_enable_disable_and_replacement(self):
        # The current template loads a harmless diagnostic hook. No historical
        # service code is run. Check the actual child, not the launcher's probe.
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            service = root / "request.py"
            service.write_text(
                "import json, os, sys\n"
                "print(json.dumps([os.getpid(), getattr(sys, 'diagnostic_pid', None), "
                "'patch' in sys.modules]))\n", encoding="utf-8")
            env = launcher_env(root)
            env.pop("MODEL_TUNING_RUNTIME_PATCH_ENTRYPOINT", None)
            env.pop("MODEL_TUNING_RUNTIME_PATCH_ENABLE", None)
            env.pop("PYTHONPATH", None)
            env["PYTHONNOUSERSITE"] = "1"
            command = [Path(sys.executable).as_posix(), service.as_posix()]

            def launch(argv):
                out = subprocess.run(argv, cwd=root, env=env, text=True, capture_output=True, timeout=30)
                self.assertEqual(out.returncode, 0, out.stderr)
                return json.loads(out.stdout)

            with tempfile.TemporaryDirectory(dir=root) as staging:
                pkg = Path(staging) / "candidate"
                shutil.copytree(TEMPLATE, pkg)
                (pkg / "patch.py").write_text(
                    "import sys, os\ndef activate():\n    sys.diagnostic_pid = os.getpid()\n",
                    encoding="utf-8")
                wrapped = [bash_path(), (pkg / "run_with_patch.sh").as_posix(), *command]
                self.assertEqual(launch(wrapped)[1:], [None, False])
                env["MODEL_TUNING_RUNTIME_PATCH_ENABLE"] = "1"
                pid, marker, loaded = launch(wrapped)
                self.assertEqual(marker, pid)
                self.assertTrue(loaded)
                env["MODEL_TUNING_RUNTIME_PATCH_ENABLE"] = "0"
                self.assertEqual(launch(wrapped)[1:], [None, False])
            self.assertFalse(pkg.exists())
            env["MODEL_TUNING_RUNTIME_PATCH_ENABLE"] = "1"
            self.assertEqual(launch(command)[1:], [None, False])


if __name__ == "__main__":
    unittest.main()
