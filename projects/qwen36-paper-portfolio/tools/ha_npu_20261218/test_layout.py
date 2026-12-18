import unittest
from unittest.mock import patch
from layout_dp import solve, plan, audit, PATHS


class Layout(unittest.TestCase):
    def test_transform_changes_decision(self):
        cost,path = solve({"T":1,"H":3},{"THV":5,"HHV":1,"TTK":0.1},{"HV":2,"TK":10})
        self.assertEqual((cost,path),("HHV",6))

    def test_reject_inexact(self):
        frame = {p:dict(ok=p!="HHV",edges=[1 if p[0]=="H" else 3, 0 if p=="HHV" else 2,1])
                 for p in PATHS}
        result=plan([frame])
        self.assertNotIn("HHV",result["pack"])
        frame["THK"]["ok"]=False
        with self.assertRaises(ValueError):
            plan([frame])


class FrozenAudit(unittest.TestCase):
    key = (4090,2)
    unseen = (4088,2)

    def frames(self, winner="HHV"):
        def trial(path):
            edges = [1, 1 if path==winner else 5, 1]
            return dict(ok=True,edges=edges,total=sum(edges))
        return [(self.key,{p:trial(p) for p in PATHS}) for _ in range(70)]

    def report(self,frames):
        with patch("layout_dp.read",return_value=frames):
            result = audit(None)
        self.assertEqual((result["warm"],result["calibration"],result["holdout"]),(1,32,37))
        self.assertEqual(result["served"],"native")
        self.assertFalse(result["formal"])
        return result

    def test_exact_shadow_with_incremental_coverage(self):
        result = self.report(self.frames())
        self.assertTrue(result["deployment_safe"])
        self.assertTrue(result["heldout_specialized_exact"])
        self.assertEqual(result["heldout_specialized_frames"],37)
        self.assertEqual(result["heldout_ms"]["planned"],111)
        self.assertEqual(result["wins_vs_fixed"],37)

    def test_first_frame_disqualifies_plan_without_refitting(self):
        frames = self.frames()
        frames[0][1]["HHV"]["ok"] = False
        result = self.report(frames)
        self.assertTrue(result["tp4_selected_exact"])
        self.assertEqual(result["selected_counts"],{"HHV":37})
        self.assertFalse(result["deployment_safe"])
        self.assertEqual(result["selected_mismatch_steps"],
                         [dict(step=1,key=str(self.key),path="HHV")])

    def test_global_workspace_rejection_on_unseen_key(self):
        frames = self.frames()
        for i in range(33,70):
            paths = frames[i][1]
            paths["HHV"] = dict(ok=False,rejected_at=34)
            frames[i] = (self.unseen,paths)
        result = self.report(frames)
        self.assertEqual(result["plans"][str(self.key)]["selected"],"HHV")
        self.assertEqual(result["selected_counts"],{"THK":37})
        self.assertTrue(result["tp4_selected_exact"])
        self.assertFalse(result["deployment_safe"])
        self.assertEqual(result["selected_rejected_at"],{"HHV":34})
        self.assertEqual(result["selected_mismatch_steps"],[])
        self.assertEqual(result["heldout_seen_frames"],0)
        self.assertEqual(result["unseen_shapes"],37)
        self.assertEqual(result["heldout_non_native_frames"],0)
        self.assertIsNone(result["heldout_non_native_exact"])
        self.assertIsNone(result["heldout_specialized_exact"])

    def test_holdout_failure_is_not_rerouted(self):
        frames = self.frames()
        frames[33][1]["HHV"]["ok"] = False
        result = self.report(frames)
        self.assertEqual(result["selected_counts"],{"HHV":37})
        self.assertFalse(result["tp4_selected_exact"])
        self.assertFalse(result["deployment_safe"])
        self.assertFalse(result["heldout_specialized_exact"])
        self.assertNotIn("planned",result["heldout_ms"])
        self.assertIsNone(result["wins_vs_fixed"])

    def test_fixed_only_and_unrelated_failures(self):
        frames = self.frames("HHK")
        frames[0][1]["HHV"]["ok"] = False
        frames[69][1]["TTK"] = dict(ok=False,rejected_at=70)
        result = self.report(frames)
        self.assertTrue(result["deployment_safe"])
        self.assertEqual(result["heldout_seen_frames"],37)
        self.assertEqual(result["heldout_non_native_frames"],37)
        self.assertTrue(result["heldout_non_native_exact"])
        self.assertEqual(result["heldout_specialized_frames"],0)
        self.assertIsNone(result["heldout_specialized_exact"])

    def test_numeric_failure_is_key_specific(self):
        frames = self.frames()
        frames[0] = (self.unseen,frames[0][1])
        frames[0][1]["HHV"]["ok"] = False
        result = self.report(frames)
        self.assertTrue(result["deployment_safe"])
        self.assertEqual(result["mismatch_frames"]["HHV"],1)
        self.assertEqual(result["selected_mismatch_steps"],[])
