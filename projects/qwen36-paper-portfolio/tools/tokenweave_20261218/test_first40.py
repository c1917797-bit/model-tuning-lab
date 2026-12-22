"""Synthetic tests against the actual 34-request event and MTP1 contracts."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import first40 as d
import test_observe

KEY = "request-23"
IDX = d.KEYS.index(KEY)


def synthetic():
    frames,cases,shapes = test_observe.fixture(65536)
    events = d.s.obs.bind(frames,cases,65536,shapes)[0]
    layout = [f["rows"] for f in frames]
    arm = dict(layout=layout, rows=list(cases.values()), events=list(events.values()),
               summary=dict(sse_set_sha256="A"), release=1, pid=1)
    records, committed, extras, proj = {}, {}, {}, {}
    for i,k in enumerate(d.KEYS):
        e = events[i][0]
        history = [(start,n,slot,sum(t[2] for t in frame[:slot]),sum(t[2] for t in frame),len(frame))
                   for frame in layout[:e.step] for slot,(key,start,n,_) in enumerate(frame)
                   if key == i and start<65536]
        records[k] = dict(prompt=i, history=history, step=e.step, flat=0, score_rows=e.width,
                          top1="a"*64, choice="a"*64, margin=0.25)
        committed[k] = [("a"*64,"b"*64)] * 512
        extras[k] = {512:("clipped","c"*64,"d"*64,"e"*64)}
        proj[k,65535] = dict(inputs=["f"*64]*4,local_sums=["c"*64]*4,reduced="b"*64,
                             loc=dict(step=e.step,row=e.offset+e.length-1))
    state = dict(arm=arm, summary=dict(owner="A",source="obs",logits_dtype="float",
                                     vocab=12345,committed=17408),
                 committed=committed, extras=extras)
    return NS(state=state,live=((arm,dict(records=records),proj),[]),owner=Path("A"), rc=0)


class Diagnostic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = synthetic()

    def other(self, phase="B"):
        r = deepcopy(self.a)
        r.state["summary"]["owner"] = phase
        r.state["arm"].update(release=ord(phase),pid=ord(phase),summary=dict(sse_set_sha256=phase))
        r.owner = Path(phase)
        return r

    def test_A_is_history_only(self):
        result = d.report(dict(A=self.a))
        self.assertEqual(result["not_evaluated"],["B","R"])
        self.assertTrue(all(x is None for x in result["comparisons"].values()))
        self.assertEqual(list(result["first_sampling"]),[KEY,"request-01"])
        first = result["first_sampling"]["request-01"]["A"]
        self.assertEqual(first["worker_rank"],2)
        self.assertEqual(first["prefill"][0]["slot"],1)
        self.assertEqual(first["prefill"][-1]["start"]+first["prefill"][-1]["length"],65536)
        self.assertEqual(first["batch"],["request-01"])
        with self.assertRaises(ValueError):
            d.report(dict(A=self.a,R=self.other("R")))

    def test_scans_real_earliest_not_chosen_focus_and_redacts(self):
        b = self.other()
        b.state["committed"][KEY][0] = ("z"*64,"b"*64)
        b.state["committed"]["request-02"][505] = ("a"*64,"x"*64)
        b.state["arm"]["rows"][IDX]["ids"][0] = 19234567
        b.live[0][2][KEY,65535]["local_sums"][0] = "d"*64
        result = d.report(dict(A=self.a,B=b))
        report = result["comparisons"]["AB"]
        self.assertEqual(report["first"]["hidden"]["request"],KEY)
        self.assertEqual(report["first"]["output"]["position"],1)
        self.assertEqual(report["first"]["numeric"]["request"],"request-02")
        self.assertEqual(report["first"]["aligned_numeric"]["position"],506)
        self.assertEqual(report["measured_exact"],31)
        self.assertIn("request-02",result["first_sampling"])
        self.assertEqual(report["first_projection_delta"][KEY]["changed"],["local_sums"])
        raw = json.dumps(result)
        self.assertNotRegex(raw,r"[a-z0-9]{64}|19234567|0\.25")
        self.assertIsNone(result["comparisons"]["RB"])

    def test_placement_first_then_unaligned_hidden(self):
        b = self.other()
        arm = b.state["arm"]
        arm["layout"][0][0][2] -= 1
        e = arm["events"][IDX][0]
        arm["events"][IDX][0] = e._replace(slot=e.slot+1)
        before = d.differences(d.index(self.a),d.index(b))
        self.assertTrue(before["committed_exact"])
        self.assertFalse(before["sampler_exact"])
        self.assertEqual(before["first"]["layout"]["step"],1)
        self.assertEqual(before["first"]["slot"]["slots"],[e.slot,e.slot+1])
        self.assertNotIn("numeric",before["first"])
        b.state["committed"][KEY][0] = ("x"*64,"b"*64)
        after = d.differences(d.index(self.a),d.index(b))
        self.assertFalse(after["first"]["numeric"]["aligned_history"])
        self.assertNotIn("aligned_numeric",after["first"])
        self.assertEqual(after["aligned_committed"],0)

    def test_bonus_and_draft_are_distinct(self):
        b = self.other()
        b.state["extras"][KEY][512] = ("clipped","c"*64,"x"*64,"e"*64)
        diff = d.differences(d.index(self.a),d.index(b))
        self.assertTrue(diff["committed_exact"])
        self.assertFalse(diff["unused_bonus_exact"])
        self.assertEqual(diff["first"]["bonus_logits"]["position"],512)
        self.assertNotIn("logits",diff["first"])
        events = b.state["arm"]["events"][IDX]
        events[1] = events[1]._replace(draft="p"*64)
        diff = d.differences(d.index(self.a),d.index(b))
        self.assertEqual(diff["first"]["draft"]["position"],2)
        self.assertNotIn("aligned_numeric",diff["first"])
        # A rejected draft can still be paired with the bonus on the accepted side.
        events[1] = events[1]._replace(role="rejected", accepted=False)
        b.state["extras"][KEY][2] = ("rejected","w"*64,"b"*64,"e"*64)
        diff = d.differences(d.index(self.a),d.index(b))
        self.assertEqual(diff["first"]["bonus_hidden"]["position"],2)

    def test_committed_bonus_keeps_the_emitted_position(self):
        b = self.other()
        b.state["committed"][KEY][2] = ("x"*64,"b"*64)
        diff = d.differences(d.index(self.a),d.index(b))
        self.assertEqual(diff["first"]["numeric"]["position"],3)
        self.assertEqual(diff["first"]["numeric"]["roles"],["bonus","bonus"])
        self.assertNotIn("bonus_hidden",diff["first"])

    def test_late_context_preserves_both_active_batches(self):
        b = self.other()
        b.state["committed"][KEY][25] = ("x"*64,"b"*64)
        ab = d.report(dict(A=self.a,B=b))["comparisons"]["AB"]
        x = ab["late_context"][KEY]
        self.assertEqual(x["position"],26)
        self.assertTrue(x["same_batch"] and x["same_prefix"] and x["same_shape"])
        self.assertEqual(x["first_through_position"],{})
        for step in x["steps"]:
            self.assertEqual(step["batch"][step["slot"]]["request"],KEY)
            self.assertEqual(sum(r["length"] for r in step["batch"]),step["height"])

    def test_equal_cuts_do_not_imply_equal_row_geometry(self):
        b = self.other()
        _,first,_ = b.live[0]
        rows = first["records"][KEY]["history"]
        rows[0] = (*rows[0][:3],rows[0][3]+1,rows[0][4]+1,rows[0][5])
        b.state["committed"][KEY][0] = ("x"*64,"b"*64)
        ab = d.report(dict(A=self.a,B=b))["comparisons"]["AB"]
        groups = ab["prefill"]["groups"]
        self.assertEqual(groups["same_cuts_different_rows"]["hidden"],1)
        self.assertEqual(groups["same_cuts_different_rows"]["output"],0)
        self.assertEqual(groups["identical_placement"]["requests"],31)

    def test_population_distinguishes_first_and_late_drift(self):
        b = self.other()
        b.state["arm"]["rows"][IDX]["ids"][84] += 1
        b.live[0][2][KEY,65535]["inputs"][0] = "g"*64
        report = d.report(dict(A=self.a,B=b))
        pre = report["comparisons"]["AB"]["prefill"]
        self.assertEqual(pre["equal_worker_ranks"],32)
        row = pre["groups"]["identical_placement"]
        self.assertEqual((row["projection_sample"],row["output"],row["any_output"]),(1,0,1))

    def test_R_never_erases_free_difference(self):
        b,r = self.other(), self.other("R")
        for arm in (b,r):
            arm.state["committed"][KEY][25] = ("j"*64,"k"*64)
        b.rc = 2
        report = d.report(dict(A=self.a,B=b,R=r))
        ab,rb,ar = [report["comparisons"][k] for k in ("AB","RB","AR")]
        self.assertFalse(ab["sampler_exact"])
        self.assertTrue(rb["sampler_exact"])
        self.assertFalse(ar["sampler_exact"])
        self.assertEqual(report["phases"]["B"]["audit_exit"],2)
        self.assertFalse(report["causal_attribution"])
        self.assertFalse(report["full_model_state"])

    def test_refuses_unclosed_duplicate_or_changed_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            w = root/"W"
            w.mkdir()
            owner = root/"tw38-statea.test"
            owner.mkdir()
            doc = dict(arm="A",owner=owner.name,launcher=d.PINS["observe38.py"],
                       diagnostic_only=True,formal=False,free_admission=True,ordered_api_only=False)
            (w/"tw38-statea-audit.json").write_text(json.dumps(doc))
            (owner/"exit_code").write_text("0")
            (w/(owner.name+".evidence")).write_text(d.digest(owner/"exit_code")+"  ./exit_code\n")
            with self.assertRaises(ValueError):
                d.sealed(w,root,"A")
            (w/"tw38-statea-exit").write_text("0")
            self.assertEqual(d.sealed(w,root,"A")[0],owner)
            (owner/"unexpected").write_text("drift")
            with self.assertRaises(ValueError):
                d.sealed(w,root,"A")
            (root/"tw38-statea.second").mkdir()
            with self.assertRaises(ValueError):
                d.sealed(w,root,"A")
            with self.assertRaises(ValueError):
                d.sealed(w,root,"B")


if __name__ == "__main__":
    unittest.main()
