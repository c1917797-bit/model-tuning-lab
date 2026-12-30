"""Crash/restart checks against real private calibration publication files."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_ascend_handoff_resume as resume
    from switch_trial import digest


class Journal(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.order = [digest(dict(index=i)) for i in range(3)]
        self.packet = dict(contract_sha256=self.order)
        self.pin = digest(self.packet)
        self.args = dict(packet=self.packet, expected_sha256=self.pin, old_original=None)
        self.rows = []
        self.pins = []

    def publish(self, index, *, partial=False):
        folder = self.root / self.order[index]
        folder.mkdir(mode=0o700)
        raw = dict(run=index)
        write = resume.handoff.calibration._publish
        proof = write(folder, 0, raw)
        if partial:
            return folder
        row = dict(original=raw, proof_sha256=proof, contract=dict(index=index))
        self.rows.append(row)
        self.pins.append(write(folder, 1, row))
        return folder

    def test_read_only_recovery_and_one_grant_at_a_time(self):
        self.publish(0)

        def assess(**args):
            self.assertEqual(args["results"], self.rows)
            return dict(
                action="review_next_calibration" if len(self.rows) < 3 else "review_captures",
                device_requested=False,
            )

        def run(*a, **kw):
            self.publish(len(kw["results"]))
            return self.rows[-1], self.pins[-1]

        opts = dict.fromkeys(("grant", "grant_sha256", "shared", "approve", "archive"))
        with (
            patch.object(resume.handoff, "assess", side_effect=assess),
            patch.object(resume.handoff, "run_next", side_effect=run) as launch,
        ):

            def step(**kwargs):
                return resume.resume(None, None, self.root, **self.args, **kwargs)

            prior = step()
            self.assertFalse(prior["device_requested"])
            launch.assert_not_called()
            first = step(previous=prior["result_pins"], authorization=opts)
            self.assertTrue(first["device_requested"])
            self.assertEqual(first["result_pins"], self.pins)
            launch.assert_called_once()
            end = step(previous=first["result_pins"], authorization=opts)
            self.assertEqual(end["action"], "review_captures")
            self.assertEqual(step()["result_pins"], self.pins)
            with self.assertRaises(ValueError):
                step(authorization=opts)
            self.assertEqual(launch.call_count, 2)

    def test_gap_or_missing_second_file_is_not_permission_to_repeat(self):
        self.publish(1, partial=True)
        with patch.object(resume.handoff, "run_next") as launch:
            for i in (0, 1):
                with self.assertRaises(ValueError):
                    resume.resume(None, None, self.root, **self.args, authorization={})
                if not i:
                    self.publish(0)
            launch.assert_not_called()

    def test_changed_original_previous_pin_and_failed_attempt(self):
        directory = self.publish(0)

        def read(previous=()):
            return resume._load(self.root, self.packet, self.pin, previous)

        self.assertEqual(read()["results"], self.rows)
        with self.assertRaises(ValueError):
            read([digest("other")])
        original = directory / "00000000.json"
        data = original.read_bytes()
        original.write_bytes(data.replace(b'"run": 0', b'"run": 1'))
        with self.assertRaises(ValueError):
            read()
        original.write_bytes(data)
        (directory / "failure.json").write_text("{}")
        with self.assertRaises(ValueError):
            read()
