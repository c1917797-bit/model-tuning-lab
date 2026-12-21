"""Synthetic offline receipts. No NPU dependencies or performance claims."""
from copy import deepcopy
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import witness27 as w
import test_q64free27 as fx
import test_q64native27 as replay


def frame():
    requests = w.z.OBS.fc.KEYS
    rows = [dict(request=str(i),ids=[12345]*512) for i in range(len(requests))]
    frames = {}
    geometry = w.p.inverse(7180)[5388]
    for i, key in enumerate(requests):
        for j, pos in enumerate(w.ANCHORS):
            loc = dict(step=i*12+j, slot=7, row=5388, start=pos, q=1, total=7180,
                       split=False, length=7180, piece=0, local=5388)
            frames[key,pos] = dict(loc=loc,inputs=["a"]*4,local_sums=["b"]*4,reduced="c")
    control = (dict(rows=rows),None,frames)
    arms = dict(A=deepcopy(control), R=deepcopy(control), C=deepcopy(control))
    change = arms["C"][2][w.z.KEY,0]
    change["loc"].update(split=True,piece=geometry[0],local=geometry[1],length=geometry[2])
    return arms


PASS = dict(gates={"layout":True}, replay_exact=True)
FAIL = dict(gates={"layout":False}, replay_exact=False)


class Witness(unittest.TestCase):
    def test_native_counterexample(self):
        arms = frame()
        arms["A"][0]["rows"][w.z.I]["ids"][26] += 1
        arms["A"][2][w.z.KEY,0]["reduced"] = "d"
        out = w.compare(arms,PASS)
        self.assertEqual(out["counts"]["anchors"],384)
        self.assertEqual(out["counts"]["native_sequence_counterexamples"],1)
        self.assertEqual(out["counts"]["joint_AR_change_equal_RC_at_zero"],1)
        self.assertEqual(out["requests"][w.z.KEY]["first_output_difference"],
                         dict(AR=27,AC=27,RC=None))
        self.assertTrue(out["requests"][w.z.KEY]["same_nonempty_AR_positions"])
        self.assertEqual(out["sequence_groups"]["A_differs_R_equals_C"],1)
        self.assertEqual(out["pairs"]["RC"]["same_local"],384)
        self.assertEqual(out["focus_zero"]["stages"],dict(AR="all_reduce",AC="all_reduce",RC="equal"))
        self.assertEqual(out["conditional_k64"]["observed_R_match"],1)
        self.assertFalse(out["numerical_gate_passed"])
        self.assertNotIn("12345",json.dumps(out))

    def test_distinct_reductions_and_hidden_input_change(self):
        arms = frame()
        for u in ("A","R"):
            arms[u][2][w.z.KEY,0]["reduced"] = u
        arms["A"][2][w.z.KEY,7167]["inputs"][3] = "d"
        arms["C"][2][w.z.KEY,7167]["reduced"] = "e"
        arms["A"][0]["rows"][w.z.I]["ids"][511] += 1
        arms["R"][0]["rows"][w.z.I]["ids"][511] += 2
        out = w.compare(arms,FAIL)
        self.assertFalse(out["replay_exact"])
        self.assertEqual(out["sequence_groups"]["all_distinct"],1)
        self.assertEqual(out["counts"]["joint_AR_change"],1)
        self.assertEqual(out["counts"]["joint_AR_change_equal_RC"],0)
        self.assertEqual(out["requests"][w.z.KEY]["all_reduce_after_equal_inputs_and_local"]["AC"],[0])
        self.assertEqual(out["requests"][w.z.KEY]["first_output_difference"]["RC"],512)

    def test_padding_is_not_assumed(self):
        arms = frame()
        loc = arms["R"][2][w.z.KEY,0]["loc"]
        loc.update(length=8064)
        counts = w.compare(arms,FAIL)["conditional_k64"]
        self.assertEqual(counts["unpadded_match"],1)
        self.assertEqual(counts["observed_R_padded"],1)
        self.assertEqual(counts["observed_R_match"],0)
        loc["step"] += 1
        out = w.compare(arms,FAIL)
        self.assertEqual(out["conditional_k64"]["observed_R_same_placement"],0)
        self.assertIsNone(out["focus_zero"]["C_split_check"]["matches_R"])

    def test_incomplete_or_invalid(self):
        for corrupt in (lambda x:x[2].pop((w.z.KEY,0)),
                        lambda x:x[2][w.z.KEY,0]["local_sums"].pop(),
                        lambda x:x[0]["rows"][w.z.I]["ids"].pop(),
                        lambda x:x[0]["rows"][w.z.I].update(request="other")):
            arms = frame()
            corrupt(arms["C"])
            with self.assertRaises(ValueError):
                w.compare(arms,FAIL)
        with self.assertRaisesRegex(ValueError,"verdict"):
            w.compare(frame(),dict(PASS,replay_exact=False))

    def test_three_sealed_receipts(self):
        fx.Launch.setUpClass()
        self.addCleanup(fx.Launch.doClassCleanups)
        fixture = fx.Launch()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        _,oa,_ = fixture.observed("Aobs")
        _,oc,pin = fixture.observed("Bobs")
        # The two synthetic native owners initially use identical PID, clock and SSE
        # identifiers. Give the free fixture independent receipts, keeping its choices.
        root = oa/"Aobs"
        def update(path, **values):
            data = json.loads(path.read_bytes())
            path.write_bytes(json.dumps(dict(data,**values)).encode()+b"\n")
        update(root/"pid.json",pid=55)
        update(root/"cleanup.json",pid=55)
        update(root/"client/CLIENT_RESULT.json",release_ns=1055)
        for i,key in enumerate(w.z.OBS.fc.KEYS):
            folder = root/"client"/key
            path = folder/"response.sse"
            path.write_bytes(path.read_bytes().replace(b"synthetic-Aobs-",b"synthetic-free-"))
            update(folder/"receipt.json",response_id=f"synthetic-free-{i}",sse_sha256=w.z.digest(path))
        mock = replay.Replay()
        mock.root, mock.ctx, mock.source = fixture.root, fixture.ctx, oc
        with patch.dict(w.z.OBS.fc.INPUTS,{65536:("input",pin,0)}):
            ctx,_ = w.n.prepare(fixture.ctx,oc,fixture.receipts)
            with patch.object(fixture,"ctx",ctx),patch.object(fixture,"stage",mock.stage), \
                 patch.object(w.z,"expected",w.n.expected), \
                 patch.object(w.z,"inspect",side_effect=lambda ctx,owner,*args:w.n.inspect(ctx,owner)):
                _,owner,_ = fixture.observed("Aobs")
            with patch.object(w.z,"setup",return_value=(fixture.ctx,fixture.receipts)):
                opt = NS(control=oa,candidate=oc,ordered=owner,helpers=None,frozen=None,coverage_pin="")
                out = w.audit(opt)
                self.assertFalse(out["replay_exact"])
                self.assertEqual(out["pairs"]["AR"]["exact_sequences"],32)
                self.assertEqual(out["pairs"]["AC"]["exact_sequences"],31)
                self.assertEqual(out["sequence_groups"]["C_differs_A_equals_R"],1)
                self.assertEqual(out["pairs"]["RC"]["same_reduced"],384)
                self.assertNotRegex(json.dumps(out),r"[a-f0-9]{64}|prompt|\bids\b")
                opt.control = owner
                with self.assertRaisesRegex(ValueError,"owner identity"):
                    w.audit(opt)


if __name__ == "__main__":
    unittest.main()
