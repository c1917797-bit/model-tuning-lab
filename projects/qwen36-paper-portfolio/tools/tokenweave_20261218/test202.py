import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import qualify202 as q
import queue202 as qp


class TestTiming(unittest.TestCase):
    def setUp(self):
        self.cross=dict(response_control_exact=True,matched_tokens=16384,
                        release_vs_control=32,same_packet_widths=32,same_geometry=True,
                        same_observed_order=True,step_counts=[329,333,333],
                        first_change_records_equal=True,full_changed_streams_reproduced=12,
                        changed=12,native_vs_control=20,native_vs_release=20,
                        free=q.probe.PRIOR[32][2])
        self.ctrl=dict(all_ids_equal=True,same_packet_widths=True,same_frames=True,
                       order=dict(verified_native_enqueues=34,measured_waves=[32],
                                  complete_single_wave=True,all_queued_in_dispatch_order=True))
        self.base=dict(wheel=q.probe.deploy.WHEEL,profile=32,common="c")
        self.v=dict(self.base,native="a",owner="b",peak=32,coverage=dict(direct_exercised=True),
                    proof=dict(pids=[1,2,3,4],direct_calls=10,input_checks=756,output_checks=756,
                               projection_rows=[8032],resident=0,mixed_events=1))
        self.m=dict(self.base,owner="m",measured_exact=20,proof=self.cross,A=dict(owner="a"),
                    B=dict(peak_http=32,direct_calls=10,resident_roundtrips=0))
        self.c=dict(self.ctrl,source=self.cross["free"],owner="c")
        self.n=dict(self.ctrl,three=self.cross,source=q.SOURCES[32][2],owner="n")

    def verify(self):
        return q.validate(32,"c",self.v,self.c,self.m,self.n)

    def test_scoped(self):
        x=self.verify()
        self.assertTrue(x["timing_only"])
        self.assertFalse(x["free_lossless"] or x["worker_state_proven"])
        for k,v in dict(matched_tokens=16383,same_observed_order=False,
                        step_counts=[329,333,332],full_changed_streams_reproduced=11,
                        native_vs_control=31,same_packet_widths=31).items():
            self.assertFalse(q.exact(dict(self.cross,**{k:v}),self.ctrl))

    def test_independence(self):
        for rec,key,value in [(self.c,"owner","a"),(self.v["proof"],"output_checks",755),
                              (self.m["B"],"direct_calls",0),(self.v["proof"],"pids",[1,1,2,3]),
                              (self.n,"source","x"),(self.c["order"],"measured_waves",[12,20])]:
            with patch.dict(rec,{key:value}),self.assertRaises((ValueError,RuntimeError,AssertionError)):
                self.verify()

    def test_rotation(self):
        slots=qp.schedule()
        self.assertEqual(len(set(slots)),12)
        for k in (32,64):
            self.assertEqual([x for n,x in slots if n==k],
                             [f"q{k}-r{r}-{a}" for r in range(1,4) for a in "ab"])
        with TemporaryDirectory() as tmp:
            u,z=[Path(tmp)/x for x in "uz"]
            u.mkdir()
            z.mkdir()
            with patch.multiple(qp,U=u,Z=z):
                (u/"queue.log").write_text('{"event": "released", "owner": "abc"}\n')
                self.assertEqual(qp.handoff(),"abc")
                (u/"terminal.json").touch()
                (z/"queue.log").touch()
                self.assertEqual(qp.handoff(),"")
                (z/"terminal.json").touch()
                self.assertIsNone(qp.handoff())

    def test_native_variability(self):
        from audit202 import classify
        cases=[(1,1,1,1,1,1),(1,1,2,1,1,1),(1,1,1,2,1,1)]
        streams=[dict(rows={j:dict(ids=[seq[i]]) for j,seq in enumerate(cases)}) for i in range(6)]
        self.assertEqual(classify(streams,range(3)),
                         dict(stable_both_identical=[0],stable_native_changed=[2],variable_native=[1],
                              variable_candidate=[2],unseen_candidate=[2]))
