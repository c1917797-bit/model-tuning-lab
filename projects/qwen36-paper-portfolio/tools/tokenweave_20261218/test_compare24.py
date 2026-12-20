"""Synthetic CPU-only coverage for the Q64 four-rank state audit."""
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

import compare24 as m


def snap(q=None,marker="a",dtype="torch.bfloat16"):
    result=dict(shape=[q,4] if q else [4,2],dtype=dtype,sha=marker*64)
    if q is not None:
        result["grid"]=[marker*64]*((q+63)//64)
    return result


def row(k,start,q):
    data={name:snap(None if name in m.STATES else q)
          for name in m.FIELDS if start or name!="conv_in_state"}
    data["final"]["dtype"]="torch.float32"
    return dict(key=k,start=start,q=q,slot=0,offset=0,ssm_slot=3,
                conv_slot=4,conv_offset=0,fla_offset=0,has_initial=bool(start),data=data)


def change(entry,field,cell=None):
    value=entry["data"][field]
    value["sha"]="c"*64
    if cell is not None:
        value["grid"][cell]="d"*64


def sample(label):
    records={}
    queries=[]
    steps=[]
    first={}
    projections={}
    for k in m.st.prev.KEYS:
        queries.append(dict(ids=[91234567]*512))
        for pos in m.st.prev.ANCHORS:
            loc=dict(step=1,slot=0,row=pos%7168,start=pos//7168*7168,q=7168,total=7168,split=False)
            projections[k,pos]=dict(loc=loc,inputs=["x"]*4,local_sums=["g"]*4,reduced="z")
        if k not in m.st.WANTED:
            continue
        prompt="private-"+k
        hist=[]
        for start in range(0,65536,7168):
            q=min(7168,65536-start)
            steps.append([[prompt,start,q,0]])
            hist.append([start,q,0,0,q,1])
            records[k,start]=row(k,start,q)
        first[k]=dict(prompt=prompt,history=hist,logits="private-score")
    obs=dict(rows=queries,layout=steps,pid=label,release=label,
             summary=dict(sse_set_sha256=label),first=[],dispatched=[])
    return (obs,dict(records=first),projections),[deepcopy(records) for _ in range(4)]


class Compare(unittest.TestCase):
    def test_cells_and_carry(self):
        a,left=sample("A")
        b,right=sample("R")
        k=m.st.WANTED[0]
        entry=right[2][k,7168]
        change(entry,"unit_q",12)
        change(entry,"fla_out",15)
        change(entry,"final")
        entry["data"]["unit_q"]["grid"][22]="e"*64
        entry["ssm_slot"]=15
        change(right[2][k,14336],"initial")
        b[0]["rows"][m.st.prev.KEYS.index(k)]["ids"][186]=82471864
        b[2][k,14335]["inputs"][2]="other"
        out=m.summarize([a,b],[left,right])
        v=out[k]
        self.assertEqual(v["first_segment_start"],7168)
        self.assertEqual(v["output_first_diff"],187)
        self.assertEqual(v["first"],[dict(rank=2,cut=["unit_q"],grid_start=7936,
                                                grid_fields=["unit_q"],
                                                different_cells=dict(unit_q=2,fla_out=1))])
        self.assertEqual(v["projection_input_diff_ranks"],{14335:[2]})
        self.assertEqual(v["ranks"][2]["first_difference"]["previous"][1]["ssm_slot"],3)
        r=v["ranks"][2]
        self.assertEqual(r["first_difference"]["locations"][1]["ssm_slot"],15)
        self.assertEqual(r["links"][1]["written_to_initial"]["different"],1)
        self.assertEqual(r["links"][1]["final_to_written"]["incomparable_dtype"],10)
        self.assertEqual(r["links"][1]["conv_slice_carry"]["same"],9)
        self.assertEqual(r["per_field"]["unit_q"]["compared_cells"],1024)
        self.assertEqual(r["per_field"]["unit_q"]["different_cells"],2)
        self.assertEqual(r["first_difference"]["changed"]["unit_q"]["prompt_range"],[7936,8000])
        self.assertIsNone(r["first_difference"]["changed"]["final"])
        self.assertIsNone(out[m.st.WANTED[1]]["first_segment_start"])
        raw=json.dumps(out,allow_nan=False)
        for hidden in ("private-", "91234567","82471864","a"*64,"d"*64):
            self.assertNotIn(hidden,raw)

    def test_missing_shape_dtype_and_unaligned_partial_cell(self):
        rows=[row("x",77,133),row("x",77,133)]
        x,y=rows
        y["data"]["initial"]["shape"]=[2,4]
        y["data"]["final"]["dtype"]="torch.bfloat16"
        x["data"].pop("ba")
        y["data"].pop("ba")
        x["data"].pop("o_input")
        y.update(fla_offset=1,conv_offset=1,offset=1)
        change(y,"k",2)
        locs=[m.describe(r,dict(start=77,q=133,offset=r["offset"],total=136,slot=0),"x")
              for r in rows]
        out=m.segment(rows,locs,{},True)
        self.assertEqual(out["incomparable"],dict(initial="shape",final="dtype",
                                                   ba="missing_both",o_input="missing_left"))
        self.assertEqual(out["first_cut"],["k"])
        grid=out["changed"]["k"]
        self.assertFalse(grid["absolute_aligned"] or grid["full_cell"])
        self.assertEqual(grid["raw_rows"],[128,129])
        self.assertEqual(grid["fla_rows"],[128,129])
        self.assertEqual(grid["prompt_range"],[205,210])
        y["data"]["k"]["grid"][2]="a"*64
        with self.assertRaisesRegex(ValueError,"grid vs whole"):
            m.segment(rows,locs,{},True)

    def test_different_boundaries(self):
        k="a"
        def path(lengths):
            records,geo={},{}
            s=0
            for q in lengths:
                records[k,s]=row(k,s,q)
                geo[s]=dict(start=s,q=q,slot=0,offset=0,total=q)
                s+=q
            return [records],geo
        a,x=path([128,256,128])
        b,y=path([256,128,128])
        change(b[0][k,384],"written")
        out=m.trace_pair([a,b],[x,y],k,0)
        self.assertFalse(out["same_all_chunks"])
        self.assertEqual(len(out["incomparable_chunks"]),3)
        self.assertEqual(len(out["segments"]),1)
        self.assertFalse(out["first_difference"]["same_logical_prefix"])
        self.assertEqual(out["first_difference"]["first_cut"],["written"])
        self.assertIsNone(out["first_difference"]["first_grid_start"])
        self.assertEqual([v["start"] for v in out["first_difference"]["previous"]],[128,256])

    def test_malformed_data(self):
        loc=dict(start=128,q=128,offset=0,slot=0,total=128)
        for mutate in (lambda r:r["data"].pop("kernel_initial"),
                       lambda r:r["data"]["beta"]["grid"].pop(),
                       lambda r:r["data"]["final"].update(sha="not-sha"),
                       lambda r:r.update(has_initial=False),
                       lambda r:r.update(fla_offset=1)):
            r=row("x",128,128)
            mutate(r)
            with self.assertRaises(ValueError):
                m.describe(r,loc,"x")
        arm,_=sample("A")
        arm[0]["layout"][0][0][2]-=1
        with self.assertRaisesRegex(ValueError,"gap"):
            m.geometry(arm,m.st.WANTED[0])

def setup_fixture(root,label):
    owner=root/label
    archive=owner/"Aobs"/"state24"
    logs=owner/"Aobs"/"q38_observe"
    archive.mkdir(parents=True)
    logs.mkdir()
    new,records=sample(label)
    first=new[1]
    first.update(role="Aobs",owner=label,trace_sha256=label,sse_set_sha256=label)
    for k in m.st.prev.KEYS:
        item=first["records"].setdefault(k,dict(prompt="private-"+k))
        item.update(request=k,hidden=dict(width=5120,dtype="bf16",sha="same"),
                    logits=dict(width=10,dtype="fp32",sha="same"))
    ref=deepcopy(new)
    ref[1].update(owner="ref",trace_sha256="ref",sse_set_sha256="ref")
    if label=="R":
        ref[1]["records"]["warmup-00"]["hidden"].update(sha="different")
    ctx=NS(keys=["one","two"],binding=dict(arm=label,observer="source"))
    if label=="R":
        change(records[3][m.st.WANTED[0],0],"g",15)
    for rank in range(4):
        head=dict(rank=rank,physical=rank+2,pid=200+rank,layer=0,source="source",
                  ba={k:dict(format=2,**snap()) for k in ("4","20")})
        lines=[head]
        for frame in new[0]["layout"]:
            prompt,start,q,n=frame[0]
            key=prompt[len("private-"):]
            lines.append(dict(layout=m.p.fx._fingerprint23([frame[0][:3]]),
                              rows=[records[rank][key,start]]))
        (logs/f"sample-{rank}.jsonl").write_bytes(json.dumps(head).encode())
        (archive/f"rank-{rank}.jsonl").write_bytes(b"".join(
            (json.dumps(row)+"\n").encode() for row in lines))
    def inspect(context,path):
        assert context is ctx and path==owner
        return new
    result,_=m.native24.audit(ctx,ref,inspect,owner)
    (root/(label+".json")).write_bytes((json.dumps(result,sort_keys=True,allow_nan=False)+"\n").encode())
    return ctx,ref,None,inspect


class Integration(unittest.TestCase):
    def test_setup_once_and_plan(self):
        # private() binds the global p at runtime just as in state24.setup.
        original=NS(mp=NS(stage=object()))
        def fake_setup(h,f,label):
            context=p.setup(h,f)
            context.mp=NS(stage=object())
            context.binding=dict(arm=label,source=label)
            def expected(ctx,root,role,port):
                return dict(launcher_sha=label,plugin_hashes={}),None
            return context,None,expected,None
        with patch.object(m.p,"setup",return_value=original) as create, \
                patch.object(m.st,"setup",fake_setup):
            self.assertEqual(set(m.plan("helpers","frozen")["arms"]),{"A","R"})
            create.assert_called_once_with("helpers","frozen")
            self.assertNotIn("binding",vars(original))

    def test_native_fails_closed(self):
        with self.assertRaisesRegex(ValueError,"native pair identity"):
            m.native24.native_first(dict(role="Aobs"),dict(role="Bobs"))
        with self.assertRaisesRegex(ValueError,"native pair identity"):
            m.native24.native_first(dict(role="Aobs",owner="same"),dict(role="Aobs",owner="same"))

    def test_cli_bound_to_reopened_ranks_and_failed_warmup(self):
        # Real state24 trace reader, native24.compare logic, receipt materialization,
        # and CLI. Synthetic geometry stands in for the prior HTTP/engine stage.
        alignment=dict(same_layout=True,http=dict(measured_exact=32,warm_exact=2),
                       warm_matches=dict(slot=1024),measured_matches=dict(slot=16384))
        with tempfile.TemporaryDirectory() as directory,patch.object(m.st.nat,"align",return_value=alignment):
            root=Path(directory).resolve()
            inputs={k:setup_fixture(root,k) for k in ("A","R")}
            args=["compare24.py","--helpers",root,"--frozen",root/"A.json",
                  "--control",root/"A","--replay",root/"R",
                  "--report",root/"A.json","--replay-report",root/"R.json"]
            output=io.StringIO()
            with patch.object(m,"paired_setup",return_value=inputs), \
                    patch.object(sys,"argv",list(map(str,args))),redirect_stdout(output):
                with self.assertRaises(SystemExit) as exc:
                    m.main()
                self.assertEqual(exc.exception.code,2)
                result=json.loads(output.getvalue())
                self.assertTrue(result["receipts"][0]["reproduced"])
                self.assertFalse(result["receipts"][1]["gates"]["warm_same_hidden"])
                self.assertFalse(result["reproduced_both"] or result["numerical_gate_passed"])
                self.assertEqual(result["scope"],"observed_replays_only")
                self.assertEqual(result["requests"][m.st.WANTED[0]]["first"][0]["rank"],3)
                for label in ("A","R"):
                    path=root/(label+".json")
                    saved=path.read_bytes()
                    path.write_bytes(saved+b" ")
                    with self.assertRaisesRegex(ValueError,"receipt drift"):
                        m.main()
                    path.write_bytes(saved)
                path=root/"A/Aobs/state24/rank-2.jsonl"
                path.write_bytes(path.read_bytes().replace(b'"physical": 4',b'"physical": 3',1))
                with self.assertRaisesRegex(ValueError,"worker binding"):
                    m.main()


if __name__=="__main__":
    unittest.main()
