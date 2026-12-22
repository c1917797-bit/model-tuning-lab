"""Deterministic CPU fixtures, no real prompt, weights or model runtime."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import anchor59 as a


class AnchorTests(unittest.TestCase):
    def test_prefix_and_exact_are_different(self):
        ref = [11]*512
        alt = ref.copy()
        alt[279] = 22
        other = alt.copy()
        other[401] = 33
        v = a.link(ref, alt, other)
        self.assertEqual(v, dict(first_vs_A=280, first_vs_V58=402, same_alternative=True, exact_V58=False))
        other[278] = 44
        self.assertFalse(a.link(ref, alt, other)["same_alternative"])
        other = alt.copy()
        other[279] = 33
        self.assertFalse(a.link(ref, alt, other)["same_alternative"])
        self.assertTrue(a.link(ref, alt, alt)["exact_V58"])
        self.assertFalse(a.link(ref, ref, ref)["same_alternative"])
        with self.assertRaises(ValueError):
            a.link(ref, alt, other[:-1])

    def test_repeated_alternative_by_native(self):
        rows = {"request-%02d" % i: [8090909]*512 for i in range(32)}
        ids = {k: deepcopy(rows) for k in a.RUNS}
        for alias in ("V58", "A27", "native28_A", "V26", "M26"):
            ids[alias][a.KEY][279] += 1
        for alias in ("V58", "V26", "M26"):
            ids[alias]["request-28"][401] += 1
        report = a.compare(ids)
        self.assertEqual(report["measured_exact"], 30)
        self.assertEqual(report["repeated"], [a.KEY, "request-28"])
        self.assertEqual(report["repeated_not_seen_in_these_natives"], ["request-28"])
        self.assertEqual(report["same_alternative"]["A27"], [a.KEY])
        self.assertEqual(report["exact_512"]["native28_C"], [])
        self.assertNotIn("8090909", json.dumps(report))
        ids["native28_C"]["request-04"][-1] += 1
        with self.assertRaisesRegex(ValueError, "ordered"):
            a.compare(ids)

    def test_file_coverage_and_original_seal(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"z").write_bytes(b"one")
            (root/"a").mkdir()
            (root/"a"/"d").write_bytes(b"two")
            raw = (sha256(b"two").hexdigest()+"  ./a/d\n"+sha256(b"one").hexdigest()+"  ./z\n").encode()
            self.assertEqual(a.inventory(root), sha256(raw).hexdigest())
            (root/"a"/"d").write_bytes(b"changed")
            self.assertNotEqual(a.inventory(root), sha256(raw).hexdigest())
            with self.assertRaisesRegex(ValueError, "receipt"):
                a.pinned(root/"a"/"d", sha256(b"two").hexdigest())

    def test_tail_binding_and_worker_mismatch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"owner"/"Aobs"
            (root/"q38_tail28").mkdir(parents=True)
            (root/"q38_observe").mkdir()
            local = [32256, 512, 10, 20, 531, 20, 12, 7700, True]
            ranks = []
            for i in range(4):
                header = dict(rank=i, physical=i+2, pid=i+7000)
                tensors = {k: "f"*64 for k in ("qkvz_input", "ba_input", "qkv", "z", "ba")}
                record = dict(header=header, layer=0, start=32256, count=512, slot=10, row=20,
                              total=7700, heights=dict(ba=7700, qkvz=7700), hashes=tensors)
                raw = json.dumps(record).encode()
                (root/"q38_tail28"/("rank-%d.json" % i)).write_bytes(raw)
                (root/"q38_observe"/("sample-%d.jsonl" % i)).write_text(json.dumps(header))
                ranks.append(dict(rank=i, sha256=sha256(raw).hexdigest(), hashes=tensors,
                                  matches={"A": {k: True for k in tensors}}))
            obs = dict(block=dict(start=32256, q=512, slot=10, begin_row=20, total=7700),
                       ranks=ranks, endpoint={"A": True})
            doc = dict(observed=obs, native_only=True, source_order="A", target=a.KEY, replay_exact=True,
                       gates={"layout": True}, service=dict(owner="owner"))
            self.assertEqual(len(a.tail(root, doc, "A", local)), 4)
            with self.assertRaisesRegex(ValueError, "layout"):
                a.tail(root, doc, "A", local[:2]+[31]+local[3:])
            (root/"q38_observe"/"sample-3.jsonl").write_text(json.dumps(dict(header, pid=9999)))
            with self.assertRaisesRegex(ValueError, "PID"):
                a.tail(root, doc, "A", local)

    def test_reconstruction_first_logical_position(self):
        ranks = [dict(rank=i, summary={k: dict(values=0, first=None) for k in ("norm_in", "ba", "qkv", "z")})
                 for i in range(4)]
        ranks[0]["summary"]["qkv"] = dict(values=8, first=[32323, 8])
        ranks[3]["summary"]["qkv"] = dict(values=5, first=[32322, 7])
        doc = dict(ranks={a.KEY: ranks}, summary={a.KEY: {"controls_stable": True}}, projection_only=True)
        proof = a.reconstructed(doc)
        self.assertEqual(proof["qkv"], dict(words=13, first_pos_rank_col=[32322, 3, 7]))
        self.assertIsNone(proof["ba"]["first_pos_rank_col"])
        ranks.pop()
        with self.assertRaisesRegex(ValueError, "reconstruction"):
            a.reconstructed(doc)


if __name__ == "__main__":
    unittest.main()
