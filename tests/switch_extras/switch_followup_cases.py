"""An existing decision can only dispatch approved local diagnostic functions."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_followup as actions
finally:
    sys.path.pop(0)


class DiagnosticLoop(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.probe = self.root / "probe"
        self.probe.mkdir()
        (self.probe / "case.json").write_text("{}")
        self.base = self.root / "measure"
        self.base.mkdir()
        self.source = dict(
            replayed=True,
            targets={
                "prefill": dict(next_action="compare_lengths_around_chunk_boundary"),
                "decode": dict(next_action="inspect_convolution_history"),
            },
        )
        self.flags = []

        def execute(name, probe, prior, base, path, old):
            self.flags.append((name, old))
            if not old:
                path.mkdir()
            return dict(example=1)

        for obj, key, kwargs in [
            (actions.feedback, "run", dict(return_value=self.source)),
            (actions, "_collect", dict(side_effect=execute)),
        ]:
            guard = patch.object(obj, key, **kwargs)
            guard.start()
            self.addCleanup(guard.stop)

    def test_only_first_call_can_collect(self):
        report = actions.run(self.probe, out=self.base)
        self.assertFalse(report["replayed"])
        self.assertEqual(self.flags, [("convolution", False), ("lengths", False)])
        again = actions.run(self.probe, out=self.base)
        self.assertEqual(again, dict(report, replayed=True))
        self.assertEqual(self.flags[2:], [("convolution", True), ("lengths", True)])
        self.source["targets"].pop("decode")
        with self.assertRaisesRegex(ValueError, "changed planning input"):
            actions.run(self.probe, replay=self.base)
        self.assertEqual(len(self.flags), 4)

    def test_wrong_phase_and_arbitrary_actions_stay_in_review(self):
        self.source["targets"]["prefill"]["next_action"] = "inspect_convolution_history"
        self.source["targets"]["decode"]["next_action"] = "../../arbitrary"
        result = actions.run(self.probe, out=self.base)["followup"]
        self.assertEqual(result["completed"], {})
        self.assertEqual(set(result["needs_review"]), {"prefill", "decode"})
        self.assertEqual(self.flags, [])

    def test_strict_replay_cannot_create_missing_outputs(self):
        with self.assertRaises(ValueError):
            actions.run(self.probe, replay=self.base)
        self.assertEqual(self.flags, [])
        self.assertFalse((self.base / "followup").exists())

    def test_reject_bad_evidence(self):
        base = dict(
            scope="offline",
            synthetic=True,
            service_evidence=False,
            device_requested=False,
            deployment_permitted=False,
            state_gate="passed",
            rollback=True,
        )
        for key in ("service_evidence", "device_requested", "deployment_permitted"):
            v = deepcopy(base)
            v[key] = True
            with self.assertRaisesRegex(ValueError, "invalid follow-up evidence"):
                actions._summarize("lengths", v)
        with self.assertRaisesRegex(ValueError, "restore native"):
            actions._summarize("lengths", dict(base, rollback=False))
        with self.assertRaisesRegex(ValueError, "native convolution"):
            actions._summarize("convolution", dict(base, native_only=True, operator_enabled=True))
