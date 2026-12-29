"""The GP must use each eligible service observation exactly once."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_online as online
finally:
    sys.path.pop(0)


class ServiceHistoryTest(unittest.TestCase):
    def setUp(self):
        self.chosen = dict(selected=["fixture"])
        self.case = dict(
            target_index="a"*64, catalog=dict(target_sha256="b"*64),
            service=dict(base_url="http://127.0.0.1:8000", model="fixture",
                         runtime_sha256="c"*64, active_implementations=["fixture"],
                         candidates=[32, 48, 80, 96], control=64))
        for i, status in enumerate(("accepted", "rejected")):
            frozen = online.schedule(self.case, self.chosen)
            row = dict(evidence=str(i)*64, gain=.1, status=status,
                       margins=[.1 if i == 0 else -.1, .1, .08, 0])
            with patch.object(online, "service_result", return_value=row):
                self.case = online.update(self.case, frozen, {})

    def test_valid_pairs_and_unlinked_history(self):
        self.assertEqual(len(online.schedule(self.case, self.chosen)["ranking"]), 2)
        for key in ("observations", "history"):
            for action in ("drop", "duplicate", "replace"):
                case = deepcopy(self.case)
                rows = case[key]
                if action == "drop":
                    rows.pop()
                elif action == "duplicate":
                    rows.append(deepcopy(rows[0]))
                else:
                    rows[1] = deepcopy(rows[0])
                with self.subTest(key=key, action=action), self.assertRaises(ValueError):
                    online.schedule(case, self.chosen)

    def test_drift_rejected_before_learning(self):
        for key, field, value in (
            ("observations", "status", "failed"),
            ("observations", "knob", 48),
            ("observations", "gain", .2),
            ("observations", "scope_id", "d"*64),
            ("observations", "plan_sha256", None),
            ("history", "feature", [1.]),
            ("history", "margins", [.1, .1, .2, 0]),
            ("history", "evidence", "e"*64),
        ):
            case = deepcopy(self.case)
            case[key][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                online.schedule(case, self.chosen)

    def test_duplicate_pair_and_duplicate_incoming_receipt(self):
        frozen = online.schedule(self.case, self.chosen)
        with patch.object(online, "service_result", return_value=dict(evidence="0"*64)):
            with self.assertRaisesRegex(ValueError, "duplicate receipt"):
                online.update(self.case, frozen, {})
        for key in ("history", "observations"):
            self.case[key].append(deepcopy(self.case[key][0]))
        with self.assertRaisesRegex(ValueError, "duplicate receipt"):
            online.schedule(self.case, self.chosen)
