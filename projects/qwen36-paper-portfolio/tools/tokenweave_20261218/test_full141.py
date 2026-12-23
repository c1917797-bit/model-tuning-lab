import hashlib
import json
from types import SimpleNamespace
import unittest

import full141 as runner
import score141


class Frozen(unittest.TestCase):
    def setUp(self):
        def canonical(v):
            return json.dumps(v, sort_keys=True).encode()
        def digest(v):
            return hashlib.sha256(canonical(v)).hexdigest()
        self.wire = SimpleNamespace(C=SimpleNamespace(canonical=canonical, digest=digest))
        self.items = []
        h = hashlib.sha256()
        for i in range(128):
            row = dict(id=str(i), ordinal=i, task="GSM8K")
            body = dict(model="qwen38-27b", max_tokens=2048, ignore_eos=False,
                        temperature=0, seed=0, n=1, top_p=1, return_token_ids=True,
                        stream=False, prompt=[i])
            identity = dict(row, body_sha256=digest(body))
            self.items.append((dict(row, prompt_tokens=1), body, identity))
            h.update(canonical(identity)+b"\n")
        self.spec = dict(task="GSM8K", first_ordinal=0, count=128, request_index_sha256=h.hexdigest())

    def test_select(self):
        runner.check_rows(self.spec, self.items, self.wire)
        with self.assertRaises(ValueError):
            runner.check_rows(self.spec, self.items[::-1], self.wire)
        with self.assertRaises(ValueError):
            runner.check_rows(self.spec, self.items[:-1], self.wire)

    def test_eos(self):
        self.items[7][1]["ignore_eos"] = True
        self.items[7][2]["body_sha256"] = self.wire.C.digest(self.items[7][1])
        with self.assertRaises(ValueError):
            runner.check_rows(self.spec, self.items, self.wire)

    def test_pin(self):
        with self.assertRaises(ValueError):
            runner.check_rows(dict(self.spec, request_index_sha256="0"*64), self.items, self.wire)


class Accuracy(unittest.TestCase):
    def arm(self, arm, wrong):
        r=[dict(ordinal=i,correct=i not in wrong,ids=str(i)) for i in range(128)]
        return dict(arm=arm,task="GSM8K",spec={},full=False,scored=r,correct=128-len(wrong))

    def test_tied_loss(self):
        v=score141.compare(self.arm("A",{2}),self.arm("B",{3}))
        self.assertEqual(v["right_to_wrong"],[3])
        self.assertEqual(v["wrong_to_right"],[2])
        self.assertEqual(v["loss_pp"],0)
        self.assertFalse(v["non_regression"])

    def test_zero(self):
        v=score141.compare(self.arm("A",range(128)),self.arm("B",range(128)))
        self.assertIsNone(v["relative_loss_pct"])
        self.assertFalse(v["lossless"] or v["full"] or v["formal"])

    def test_reject_duplicate(self):
        b=self.arm("B",set())
        b["scored"][1]["ordinal"]=0
        with self.assertRaises(ValueError):
            score141.compare(self.arm("A",set()),b)
