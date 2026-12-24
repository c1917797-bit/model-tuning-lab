"""No device or server required. Timings and proofs here are synthetic."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch, Mock
import unittest
import run162 as r


class Wrapper(unittest.TestCase):
    def test_denied_before_service(self):
        h=Mock()
        with patch.object(r.client,"qualification",side_effect=ValueError("not qualified")):
            with self.assertRaisesRegex(ValueError,"not qualified"):
                r.run(NS(h=h),None,None,None,None)
        h.owner_dir.assert_not_called()
        h.start.assert_not_called()

    def test_lifecycle(self):
        for where in ("ready","measure","identity","exit","ok"):
            with self.subTest(where=where),TemporaryDirectory() as d:
                p=Path(d)
                h=Mock()
                proc=h.start.return_value
                proc.pid=29
                proc.returncode=1 if where=="exit" else 0
                def stop(server,path):
                    self.assertIs(server,proc)
                    r.save(path/"cleanup.json",dict(pid=29,server_exit=server.returncode))
                h.stop.side_effect=stop
                if where=="ready":
                    h.ready.side_effect=ValueError("ready")
                measure=Mock(side_effect=ValueError("measure") if where=="measure" else None)
                x=dict(pid=29,start_ticks=17)
                ids=[x,dict(x,start_ticks=19) if where=="identity" else x,x]
                with patch.object(r,"identity",side_effect=ids):
                    args=(NS(h=h),p,["serve"],{},54321,measure)
                    if where=="ok":
                        r.serve(*args)
                    else:
                        with self.assertRaises(ValueError):
                            r.serve(*args)
                self.assertEqual(measure.call_count,int(where not in ("ready","identity")))
                h.stop.assert_called_once_with(proc,p)

    def test_nested_receipts(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            (root/"client").mkdir()
            r.save(root/"ENTRY_PLAN.json",{})
            r.save(root/"client/CLIENT_RESULT.json",{})
            a=r.tree(root)
            name=root/"client/response.sse"
            name.write_bytes(b"abc")
            b=r.tree(root)
            name.write_bytes(b"abd")
            self.assertEqual(len({a,b,r.tree(root)}),3)

    def test_reject_diagnostics_and_wrong_round(self):
        slot=dict(round=2,common="frozen")
        x=dict(schema="qwen38.c32.client-result/v1",round_id=2,binding="frozen",
               intent="paired",diagnostic_only=False,error=None,qualification="independent")
        r.check_client(x,slot,"independent")
        for bad in [dict(diagnostic_only=True),dict(round_id=1),dict(intent="capacity"),
                    dict(error="fail"),dict(binding="wrong"),dict(qualification="other")]:
            with self.assertRaises(ValueError):
                r.check_client(dict(x,**bad),slot,"independent")

    def test_report_and_unique_owners(self):
        owners=list("abcdef")
        t=NS(h=NS(KEYS=[str(i) for i in range(34)]))
        plan=dict(slots=list(range(6)))
        def fake(t,plan,n,owner,stamp):
            arm="AB"[n%2]
            wall=[110,100,109,100,133,100][n]*10**9
            stats=dict(wall_ns=wall,output_tok_s=r.score.TOTAL*1e9/wall,
                       ttft_ms=10+n,tpot_ms=20+n,e2e_ms=30+n)
            rec=dict(profile=32,round=n//2+1,arm=arm,owner=owner,receipt="sha"+owner,
                     inputs="case",protocol="p",base_env="env",argv="args",
                     wheel=r.score.WHEELS[32] if arm=="B" else None,
                     output_tokens=r.score.TOTAL,eligible=True,diagnostic=False,
                     warm_apc=[0,0],metrics=stats)
            rows=[dict(request_sha256=k,output_token_ids=[1]*512) for k in t.h.KEYS]
            if n==3:
                rows[2]["output_token_ids"][505]=2
            return rec,rows
        with patch.object(r.client,"qualification",return_value=plan),patch.object(r,"inspect",fake):
            out=r.report(t,None,None,"pin",owners)
            self.assertTrue(out["throughput_threshold"] and out["timing_only"])
            self.assertFalse(out["lossless"])
            self.assertEqual(out["median_gain_pct"],10)
            self.assertEqual(out["free_schedule"][1]["measured_exact"],31)
            self.assertEqual(out["free_schedule"][1]["first_differences"][0]["first_difference"],506)
            for bad in [owners[:-1],owners[:-1]+owners[:1]]:
                with self.assertRaises(ValueError):
                    r.report(t,None,None,"pin",bad)
