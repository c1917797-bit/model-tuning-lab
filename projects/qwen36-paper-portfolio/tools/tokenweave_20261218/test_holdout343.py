"""Synthetic response-level tests. No devices, model or archived payload needed."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import holdout343 as h


def stream():
    keys = list(h.KEYS)
    rows = {key: dict(request="hash-"+key, cached=768, ids=[i]*512, widths=[1]+[2]*255+[1])
            for i, key in enumerate(h.o.fc.KEYS)}
    return dict(order=keys, rows=rows, start={key: i for i, key in enumerate(keys)},
                frames=[[1, 16, 1, 2] for _ in range(32)]+[[0, 0, 2, 4] for _ in range(256)])


class Holdout(unittest.TestCase):
    def setUp(self):
        self.a = [stream() for _ in range(3)]
        self.c = [stream() for _ in range(3)]
        self.live = stream()

    def compare(self):
        return h.inspect(self.a, deepcopy(self.c), self.c, self.live)

    def test_partial_witnesses_are_not_a_service(self):
        for i in range(3):
            self.live["rows"][h.KEYS[i]]["ids"][505] = 77
        self.a[2]["rows"][h.KEYS[0]]["ids"][505] = 77
        self.c[1]["rows"][h.KEYS[0]]["ids"][505] = 77
        self.c[0]["rows"][h.KEYS[1]]["ids"][505] = 77
        # A witness for the first differing token alone must not count.
        self.c[2]["rows"][h.KEYS[2]]["ids"][505:507] = [77, 78]
        out = self.compare()
        self.assertEqual(out["source_counts"], dict(A1=29, other_free_A=1, controlled_C_only=1, unseen=1))
        self.assertEqual(out["stability"]["free_A"]["mismatches"], h.KEYS[1:3])
        self.assertEqual(out["stability"]["all_native"]["total"], 29)
        self.assertFalse(out["free_all_equal"])
        self.assertFalse(out["exact_schedule_and_output_services"])
        self.assertEqual(len(out["complete_schedule_services"]), 6)
        changes = out["vs_A1"]["changes"]
        self.assertEqual(changes[0]["witnesses"], ["C2", "A3"])
        self.assertEqual(changes[1]["witnesses"], ["C1"])
        self.assertEqual(changes[2]["witnesses"], [])
        self.assertEqual(changes[0]["position"], 506)
        self.assertEqual(changes[0]["candidate"]["step"], 254)
        self.assertNotIn('"ids"', json.dumps(out))

    def test_schedule_is_more_than_http_rank(self):
        self.a[0]["frames"][30][1] = 17
        self.a[1]["start"][h.KEYS[0]] += 1
        self.a[2]["rows"][h.KEYS[1]]["widths"][1:3] = [1, 1, 2]
        self.c[2]["order"].reverse()
        out = self.compare()
        self.assertTrue(out["free_all_equal"])
        self.assertEqual(out["source_counts"]["A1"], 32)
        self.assertEqual(out["exact_schedule_and_output_services"], ["C1", "C2"])
        self.assertEqual(len(out["same_http_order_services"]), 5)
        self.assertFalse(out["worker_state_proven"])
        self.assertFalse(out["formal"])

    def test_request_or_cache_drift_rejected(self):
        row = self.live["rows"][h.KEYS[0]]
        row["cached"] -= 1
        with self.assertRaisesRegex(ValueError, "protocol"):
            self.compare()
        row["cached"] += 1
        row["request"] += "-changed"
        with self.assertRaisesRegex(ValueError, "request bodies"):
            self.compare()

    def test_mismatched_response_control_rejected(self):
        b = deepcopy(self.c)
        b[0]["rows"][h.KEYS[-1]]["ids"][-1] += 1
        with self.assertRaisesRegex(ValueError, "native C"):
            h.inspect(self.a, b, self.c, self.live)

    def test_streams_interface(self):
        b = deepcopy(self.c)
        with patch.object(h, "all_streams", return_value=(self.a, b, self.c, self.live)) as loader:
            self.assertEqual(h.streams("e", 64), (self.a, b, self.live))
            loader.assert_called_once_with("e", 64)


if __name__ == "__main__":
    unittest.main()
