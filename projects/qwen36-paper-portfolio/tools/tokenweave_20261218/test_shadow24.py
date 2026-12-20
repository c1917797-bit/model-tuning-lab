"""CPU-only partition checks and a fully synthetic, receipt-bound four-rank comparison."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import shadow24 as s
import test_compare24 as fixture


def isolate(row):
    row.update(actual_seq=0,actual_cu=[0,row["q"]],
               isolated={f:deepcopy(row["data"][f]) for f in s.FIELDS})
    return row


class Shadow(unittest.TestCase):
    def test_partition(self):
        frame=[["a",65537,2,1],["b",65540,1,0],["c",0,128,0],["d",0,256,0]]
        row=isolate(fixture.row("d",0,256))
        row.update(slot=3,offset=131,actual_seq=2,actual_cu=[0,1,129,385,385],
                   conv_slot=3,conv_offset=129,fla_offset=129)
        info=s.metadata(row,frame)
        self.assertEqual(info["singletons"],1)
        self.assertEqual(info["fla_offset"],129)
        for override in (dict(actual_seq=1),dict(actual_cu=[0,1,128,384]),
                         dict(actual_cu=[0,2,130,386]),dict(actual_cu=[0,1,129,385,386]),
                         dict(conv_slot=99),dict(offset=129),dict(fla_offset=128),
                         dict(isolated={}),dict(actual_seq=True)):
            with self.assertRaises(ValueError):
                s.metadata(dict(row,**override),frame)

    def test_same_raw_inputs_with_prior_carry(self):
        x=isolate(fixture.row("x",128,129))
        y=deepcopy(x)
        fixture.change(y,"fla_out",1)
        def run(links=({},{})):
            return s.cross(x,y,[s.compare(r["data"],r["isolated"],s.FIELDS) for r in (x,y)],links)
        self.assertEqual(run()["classification"],"native_diff_isolated_equal")
        self.assertEqual(run()["native"]["fla_out"]["first_cell"],1)
        dirty=run([dict(written_to_initial="different"),{}])
        self.assertFalse(dirty["eligible"])
        self.assertEqual(dirty["classification"],"unverified_state_transfer")
        y["isolated"]["fla_out"]=deepcopy(y["data"]["fla_out"])
        self.assertEqual(run()["classification"],"both_differ")
        fixture.change(y,"unit_q",0)
        self.assertEqual(run()["classification"],"different_normalized_inputs")
        fixture.change(y,"g",0)
        self.assertEqual(run()["classification"],"different_raw_inputs")
        fixture.change(y,"initial")
        self.assertEqual(run()["classification"],"different_incoming_state")
        self.assertFalse(run()["eligible"])
        y["isolated"]["final"]["dtype"]="torch.float32"
        self.assertTrue(run()["eligible"] is False)
        y["isolated"]["final"]["shape"]=[2,4]
        self.assertEqual(run()["classification"],"incomparable")


def emit(path,doc):
    raw=(json.dumps(doc,sort_keys=True,allow_nan=False)+"\n").encode()
    path.write_bytes(raw)
    return s.st.sha(raw)


def lines(path,records):
    path.write_bytes(b"".join((json.dumps(item)+"\n").encode() for item in records))
    return s.digest(path)


def synthetic(root,label):
    owner=root/label
    archive=owner/"Aobs"/"state24"
    logs=owner/"Aobs"/"q38_observe"
    archive.mkdir(parents=True)
    logs.mkdir()
    new,records=fixture.sample(label)
    heads=[]
    traces={}
    pins={}
    layout=new[0]["layout"]
    for rank in range(4):
        head=dict(rank=rank,physical=rank+2,pid=200+rank,layer=0,source="observer",
                  ba={k:dict(format=2,**fixture.snap()) for k in ("4","20")})
        heads.append(head)
        states=[head]
        samples=[dict(head,logical=rank,length=65536)]
        for step,frame in enumerate(layout,1):
            prompt,start,q,_=frame[0]
            key=prompt[len("private-"):]
            row=records[rank][key,start]
            for name in ("written","initial","kernel_initial","final"):
                row["data"][name]["dtype"]="torch.float32"
            isolate(row)
            row["conv_slot"]=row["ssm_slot"]
            if label=="R" and key==s.st.WANTED[0] and rank==1:
                if start==0:
                    fixture.change(row,"fla_out",2)
                    fixture.change(row,"final")
                    fixture.change(row,"written")
                elif start==7168:
                    fixture.change(row,"initial")
                    fixture.change(row,"kernel_initial")
            states.append(dict(layout=s.p.fx._fingerprint23([frame[0][:3]]),rows=[row]))
            samples.append(dict(step=step,rank=rank,rows=frame,results=None if rank else []))
        trace=f"rank-{rank}.jsonl"
        index=f"sample-{rank}.jsonl"
        traces[trace]=lines(archive/trace,states)
        pins[index]=lines(logs/index,samples)
    prior=dict(arm=label,source=s.st.SOURCE[label],observer="observer",
               extension=s.st.sha(s.p.blob(s.HERE/"state24_fx.py")+b"\n"+s.p.blob(s.HERE/"isolate24_fx.py")))
    raw,summary=s.st.read_trace(NS(binding=prior),new[0],new[1],owner)
    gates={k:True for k in s.GATES}
    gates["trajectory"]=label=="A"
    model=dict(owner=label,trace_sha256=pins,
               layout_sha256=s.st.sha(json.dumps(layout,separators=(",",":")).encode()))
    report=dict(owner=label,prior_order=prior,state=summary,model=model,roles=["Aobs","Aobs"],
                auditor=s.PINS["native24.py"],gates=gates,reproduced=all(gates.values()))
    pin=emit(root/(label+".json"),report)
    receipt=dict(owner=label,report_sha256=pin,state_traces=traces,gates=gates,reproduced=all(gates.values()))
    return new,raw,receipt


class EndToEnd(unittest.TestCase):
    def test_fresh_comparison_and_tamper(self):
        with tempfile.TemporaryDirectory() as work:
            root=Path(work).resolve()
            a,r=(synthetic(root,k) for k in s.PAIR)
            requests=s.c.summarize([a[0],r[0]],[a[1],r[1]])
            doc=dict(arms=list(s.PAIR),pins=s.PINS,source_file=s.PINS["compare24.py"],
                     receipts=[a[2],r[2]],layer=0,requests=requests,reproduced_both=False)
            path=root/"comparison.json"
            emit(path,doc)
            args=["shadow24.py","--control",root/"A","--replay",root/"R",
                  "--report",root/"A.json","--replay-report",root/"R.json","--comparison",path]
            out=io.StringIO()
            with patch.object(sys,"argv",list(map(str,args))),redirect_stdout(out), \
                    patch.object(s.st,"setup",side_effect=AssertionError("setup called")):
                with self.assertRaises(SystemExit) as exc:
                    s.main()
                self.assertEqual(exc.exception.code,2)
                result=json.loads(out.getvalue())
                self.assertFalse(result["reproduced_both"] or result["numerical_gate_passed"])
                self.assertEqual(result["counts"]["classification"],
                                 dict(equal=158,different_incoming_state=1,native_diff_isolated_equal=1))
                self.assertEqual(result["counts"]["eligible_isolated"]["final"],{"same":159})
                self.assertEqual(result["counts"]["eligible_native"]["fla_out"]["different"],1)
                k=s.st.WANTED[0]
                first=result["requests"][k]["first"]
                self.assertEqual([x["rank"] for x in first],[1])
                self.assertEqual(first[0]["within"]["R"]["fla_out"]["first_cell"],2)
                self.assertEqual(first[0]["isolated"]["final"]["status"],"same")
                self.assertNotIn("private-",out.getvalue())
                self.assertNotIn("a"*64,out.getvalue())
                for target,reason in ((root/"R.json","receipt encoding"),
                        (root/"R/Aobs/q38_observe/sample-3.jsonl","sampler drift"),
                        (root/"A/Aobs/state24/rank-2.jsonl","state trace drift")):
                    old=target.read_bytes()
                    target.write_bytes(old.replace(b"\n",b" \n",1))
                    with self.assertRaisesRegex(ValueError,reason):
                        s.main()
                    target.write_bytes(old)
                doc["requests"][k]["ranks"][0]["paths"][0][1]["conv_slot"]+=1
                emit(path,doc)
                with self.assertRaisesRegex(ValueError,"native comparison drift"):
                    s.main()


if __name__=="__main__":
    unittest.main()
