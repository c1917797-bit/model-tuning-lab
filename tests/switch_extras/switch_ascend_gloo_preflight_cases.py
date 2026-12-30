"""Controller failure paths. Neither a mocked subprocess nor FileStore proves Gloo support."""

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_ascend_gloo_preflight as check


class GlooPreflight(unittest.TestCase):
    def test_requires_linux_loopback_before_spawn(self):
        for platform, interface in [("win32", "772"), ("linux", "1")]:
            with (
                patch.object(sys, "platform", platform),
                patch.object(Path, "read_text", return_value=interface),
                patch.object(check.subprocess, "Popen") as start,
            ):
                report = check.run(5)
                start.assert_not_called()
                self.assertEqual(report["status"], "unavailable")
                self.assertFalse(report["device_evidence"] or report["performance_measured"])
        for value in (True, 0, 121, 1.5):
            with self.assertRaises(ValueError):
                check.run(value)

    def test_not_inheriting_external_network_or_device_settings(self):
        with patch.dict(
            os.environ,
            GLOO_SOCKET_IFNAME="eth0",
            MASTER_ADDR="invalid",
            TORCH_DEVICE_BACKEND_AUTOLOAD="1",
        ):
            env = check._environment()
            self.assertEqual(env["GLOO_SOCKET_IFNAME"], "lo")
            self.assertEqual(env["GLOO_DEVICE_TRANSPORT"], "TCP")
            self.assertEqual(env["TORCH_DEVICE_BACKEND_AUTOLOAD"], "0")
            self.assertNotIn("MASTER_ADDR", env)
            self.assertEqual(os.environ["GLOO_SOCKET_IFNAME"], "eth0")

    def test_missing_repeated_or_mismatched_worker(self):
        rows = [
            dict(lane=i, pid=i + 10, state="hash", pins={"rpc": "abc"}, torch="v") for i in range(4)
        ]
        pids = [r["pid"] for r in rows]
        proof = check._check_rows(rows, pids)
        self.assertNotIn("pid", proof)
        with self.assertRaises(ValueError):
            check._check_rows(rows[:-1], pids)
        with self.assertRaises(ValueError):
            check._check_rows(rows, [10] * 4)
        for key in ("lane", "pid", "state", "torch", "pins"):
            changed = rows[:-1] + [dict(rows[-1], **{key: "changed"})]
            with self.assertRaises(ValueError):
                check._check_rows(changed, pids)

    def test_timeout_kills_and_reaps_only_launched_workers(self):
        jobs = [Mock() for _ in range(4)]
        for job in jobs:
            job.poll.return_value = None
        with (
            patch.object(check, "require_loopback"),
            patch.object(check.subprocess, "Popen", side_effect=jobs) as spawn,
            patch.object(check.time, "monotonic", side_effect=[0] * 5 + [5]),
        ):
            report = check.run(5)
        self.assertEqual(report["status"], "timeout")
        self.assertNotIn("released", report)
        for job, call in zip(jobs, spawn.call_args_list):
            job.kill.assert_called_once_with()
            job.wait.assert_called_once_with(timeout=2)
            self.assertEqual(call.args[0][1:4], ["-I", "-S", "-B"])
            self.assertEqual(call.kwargs["env"], check._environment())

    def test_abort_partial_start_and_report_worker_failure(self):
        for fail_start in (True, False):
            jobs = [Mock() for _ in range(4)]
            for job in jobs:
                job.poll.return_value = None
            jobs[0].poll.return_value = 31
            starts = jobs[:2] + [OSError("private path")] if fail_start else jobs
            with (
                patch.object(check, "require_loopback"),
                patch.object(check.subprocess, "Popen", side_effect=starts),
            ):
                report = check.run(5)
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["reason"], "OSError" if fail_start else "import")
            jobs[0].kill.assert_not_called()
            jobs[1].kill.assert_called_once_with()
            for job in jobs[:2] if fail_start else jobs:
                job.wait.assert_called_once_with(timeout=2)
