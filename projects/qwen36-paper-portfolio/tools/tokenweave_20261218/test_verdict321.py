"""Offline tests only. No original prompts, answers, service or device."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import verdict321 as v


def canonical(ids):
    return json.dumps(ids, separators=(",", ":")).encode()


def row(i, wire, **changes):
    ids, text, finish = wire
    score = dict(ordinal=i, ids=sha256(canonical(ids)).hexdigest(),
                 text=sha256(text.encode()).hexdigest(), finish=finish, length=len(ids),
                 correct=True, missing=False, last=True, private="DO_NOT_PRINT")
    return dict(score, **changes)


class TestVerdicts(unittest.TestCase):
    def setUp(self):
        x = ([829392, 4], "SECRET_TEXT", "stop")
        y = ([918327, 2, 4], "OTHER_SECRET", "stop")
        z = ([829392], "PREFIX_SECRET", "length")
        self.packets = [(7, x, y), (8, x, z), (9, x, x)]
        self.a = [row(i, a) for i, a, _ in self.packets]
        self.b = [row(7, y, correct=False, missing=True),
                  row(8, z, correct=False, missing=False, last=None), row(9, x)]

    def test_positions_and_existing_grades(self):
        report = v.join(self.a, self.b, self.packets, canonical, [7, 8, 9])
        first, prefix, exact = report["records"]
        self.assertEqual(report["lost"], [7, 8])
        self.assertEqual([r["first_difference_one_based"] for r in report["records"]], [1, 2, None])
        self.assertEqual(first["A"], dict(correct=True, missing=False, last=True, length=2, finish="stop"))
        self.assertEqual(first["B"], dict(correct=False, missing=True, last=True, length=3, finish="stop"))
        self.assertIsNone(prefix["B"]["last"])
        self.assertEqual(prefix["B"]["finish"], "length")
        self.assertEqual(exact["A"], exact["B"])
        for secret in ("829392", "918327", "SECRET", "DO_NOT_PRINT", self.a[0]["ids"], self.b[0]["text"]):
            self.assertNotIn(secret, json.dumps(report))

    def test_reject_bad_evidence_on_non_target(self):
        for change in (dict(ids="bad"), dict(text="bad"), dict(finish="length"), dict(length=3),
                       dict(ordinal=8), dict(last=0), dict(last=False), dict(missing=True),
                       dict(correct=False), dict(correct=1)):
            b = self.b[:2]+[dict(self.b[2], **change)]
            with self.subTest(change=change), self.assertRaises(ValueError):
                v.join(self.a, b, self.packets, canonical, [7])
        for targets in ([7, 7], [10], []):
            with self.assertRaises(ValueError):
                v.join(self.a, self.b, self.packets, canonical, targets)
        with self.assertRaises(ValueError):
            v.join(self.a, self.b, self.packets[:-1], canonical, [7])

    def test_unchanged_output_with_new_grades_rejected(self):
        with self.assertRaises(ValueError):
            v.join(self.a, self.b, self.packets[::-1], canonical, [8])
        recovered = [(i, x, x) for i, x, _ in self.packets]
        r = v.join(self.a, self.a, recovered, canonical, [7, 8])
        self.assertEqual(r["lost"], [])
        self.assertTrue(all(item["first_difference_one_based"] is None for item in r["records"]))

    def test_packet_metadata(self):
        src = NS(q=NS(read=lambda path: dict(shard=dict(nonce="abc", packets=[9]))),
                 batch=NS(groups=lambda data: [("batch-00007", [({"ordinal": 7}, None, None)], {})]))
        def read_http(path, body, rid):
            self.assertEqual(rid, "tw170-abc-batch-00007")
            return 9, "timestamp", [self.packets[0][1 if path.parent.name == "A" else 2]]
        src.batch.read_http = read_http
        self.assertEqual(list(v.packets(src, None, Path("A"), Path("B"))), self.packets[:1])
        src.batch.read_http = lambda *a: (8, "timestamp", [])
        with self.assertRaises(ValueError):
            list(v.packets(src, None, Path("A"), Path("B")))

    def test_replay_requires_single_byte_exact_original_audit(self):
        result = dict(profile=32, index=122, launch="launch", owner="new", wheel="wheel",
                      reference="prior", count=3,
                      versus_AB=[dict(arm="A", different=[7, 8], frozen_lost=[7, 8])])
        raw = json.dumps(result)+"\n"
        receipt = Mock()
        receipt.read_bytes.return_value = raw.encode()
        a = dict(profile=32, index=122, arm="A", owner="old", scored=self.a)
        b = dict(profile=32, index=122, arm="B", owner="new", scored=self.b)
        old = Mock(return_value=b)
        src = NS(q=NS(pin=Mock(), read=lambda path: a), s=NS(audit173=NS(audit=old)))
        data = (None, None, NS(C=NS(canonical=canonical)), 122)
        def run(count=1, text=raw):
            for _ in range(count):
                src.s.audit173.audit(None, data, 32, Path("new"), "launch")
            print(text, end="")
        def replay(**kw):
            return v.replay(src, lambda: run(**kw), receipt, sha256(raw.encode()).hexdigest(),
                            Path("part"), Path("old"), [7, 8])
        with patch.object(v, "packets", return_value=self.packets):
            self.assertEqual(replay()["frozen_lost"], 2)
            for case in (dict(count=0), dict(count=2), dict(text=raw.rstrip())):
                with self.assertRaises(ValueError):
                    replay(**case)
                self.assertIs(src.s.audit173.audit, old)


if __name__ == "__main__":
    unittest.main()
