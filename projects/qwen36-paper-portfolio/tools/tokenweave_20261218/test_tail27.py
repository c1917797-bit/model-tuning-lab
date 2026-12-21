"""Synthetic Q32 projection controls. No model, device or service."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import tail27 as t


def seal(root):
    def line(path):
        digest=sha256(path.read_bytes()).hexdigest()
        return digest+"  ./"+path.relative_to(root).as_posix()+"\n"
    (root/"exit_code").write_text("0",encoding="ascii")
    (root/"SHA256SUMS").write_text(line(root/"exit_code"),encoding="ascii")
    manifest=root.parent/(root.name+".evidence")
    manifest.write_text("".join(line(f) for f in root.rglob("*") if f.is_file()),encoding="ascii")
    return sha256(manifest.read_bytes()).hexdigest()


def head(pin,rank,weights):
    model=dict(index=t.emb.INDEX,rank=rank,tp=4,formats=dict(norm=2,qkvz=2,ba=2),
               weight_sha256=weights,eps=1e-6,norm="torch.ops._C_ascend.npu_gemma_rms_norm",
               gemm="torch.nn.functional.linear",order=["q","k","v","z","b","a"])
    return dict(pin=pin,rank=rank,physical=rank+2,worker=101+rank,model=model,torch="cpu",torch_npu="toy")


def synthetic(rank=0):
    """Height affects QKV, offset affects Z. Only rank 3 differs at height 7168."""
    def hash_cell(height,offset):
        group=height>=7168 and not (height==7168 and rank==3)
        return dict(qkv=("a" if group else "b")*64,z=("c" if offset==20 else "d")*64)
    hashes={tag:hash_cell(*map(int,tag.split("_"))) for tag in t.TAGS}
    def delta(a,b,k):
        if hashes[a][k]==hashes[b][k]:
            return dict(values=0,rows=0,first=None)
        return dict(values=2,rows=1,first=[32256+rank,1])
    doc=dict(norm="e"*64,hashes=hashes,repeat=deepcopy(hashes),
             delta={label:{k:delta(a,b,k) for k in t.KEYS} for label,a,b in t.pairs()})
    prior={}
    for side,tag in (("A","7700_20"),("C","574_62")):
        prior[side+".norm_in"]=doc["norm"]
        prior.update({side+"."+k:v for k,v in hashes[tag].items()})
    ref=dict(length=32768,row=dict(start=32256),hashes=prior,delta=deepcopy(doc["delta"]["original"]))
    return doc,ref


class Tail(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(t.HEIGHTS,(574,640,1024,1792,2048,3584,4096,7168,7700))
        self.assertEqual(len(set(t.TAGS)),18)
        self.assertEqual(set(t.TAGS),{f"{m}_{o}" for m in t.HEIGHTS for o in (20,62)})
        pairs={key:(a,b) for key,a,b in t.pairs()}
        self.assertEqual(len(pairs),12)
        self.assertEqual(pairs["original"],("7700_20","574_62"))
        for o in (20,62):
            self.assertEqual(pairs[f"height_{o}"],(f"7700_{o}",f"574_{o}"))
        for m in t.HEIGHTS:
            self.assertEqual(pairs[f"offset_{m}"],(f"{m}_20",f"{m}_62"))
        t.validate(*synthetic())

    def test_plan_and_parent_sha(self):
        loc=dict(A=dict(total=7700,offset=20),C=dict(total=574,offset=62))
        case=dict(key="request-20",length=32768,rows=[dict(start=32256,end=32768,loc=loc)])
        pins=dict(t.PINS,**{"tail27.py":"e"*64,"tail27_owner.sh":"f"*64})
        with patch.object(t.tw_capture,"sha",side_effect=lambda path:pins[path.name]), \
             patch.object(t.base,"load_plan",return_value=dict(cases=[case])) as load:
            _,_,plan=t.setup()
            load.assert_called_once_with(t.HERE/"tw27-place-plan.json",t.PIN)
            self.assertEqual(plan.pop("pin"),t.base.identity(plan))
            self.assertEqual((plan["parent"],plan["receipt"]),(t.PIN,t.RECEIPT))
            self.assertFalse(plan["formal"])
            pins["tail27.py"]="0"*64
            self.assertNotEqual(t.setup()[2]["pin"],t.base.identity(plan))
            loc["C"]["offset"]=20
            with self.assertRaisesRegex(ValueError,"tail placement"):
                t.setup()
            loc["C"]["offset"]=62
            for key in t.PINS:
                with self.subTest(key=key),patch.dict(pins,{key:"1"*64}), \
                     self.assertRaisesRegex(ValueError,"parent changed"):
                    t.setup()

    def test_parent_and_repetition(self):
        for change in (lambda x,y:x["repeat"]["1792_62"].update(z="9"*64),
                       lambda x,y:x["hashes"].pop("640_20"),
                       lambda x,y:x["delta"].pop("offset_1024"),
                       lambda x,y:y["hashes"].update({"A.norm_in":"9"*64}),
                       lambda x,y:y["hashes"].update({"C.z":"9"*64}),
                       lambda x,y:y["delta"]["qkv"].update(first=[32256,2])):
            x,y=synthetic()
            change(x,y)
            with self.assertRaises(ValueError):
                t.validate(x,y)

    def test_count_and_first_position(self):
        for bad in (dict(first=[0,1]),dict(first=[32768,0]),dict(first=[32256,1536]),
                    dict(first=[32256,-1]),dict(first=[32256,True]),
                    dict(first=[32767,0],rows=2),dict(rows=0),dict(rows=3),
                    dict(rows=True),dict(values=1537),dict(first=None),
                    dict(rows=0,values=0,first=None)):
            x,y=synthetic()
            x["delta"]["offset_640"]["z"].update(bad)
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                t.validate(x,y)
        x,y=synthetic()
        x["delta"]["height_20"]["z"].update(values=1,rows=1,first=[32256,0])
        with self.assertRaisesRegex(ValueError,"counts"):
            t.validate(x,y)

    def test_first_column_limits_remaining_words(self):
        for field,width,label in (("qkv",2560,"height_20"),("z",1536,"offset_574")):
            for rows in (1,2):
                x,y=synthetic()
                delta=x["delta"][label][field]
                capacity=(rows-1)*width+1
                delta.update(rows=rows,values=capacity,first=[32768-rows,width-1])
                t.validate(x,y)
                delta["values"]+=1
                with self.subTest(field=field,rows=rows),self.assertRaisesRegex(ValueError,"first"):
                    t.validate(x,y)

    def test_four_workers_and_audit_scope(self):
        import strict24
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            here=root/"work"/"diagnostic"
            here.mkdir(parents=True)
            out=root/"owner"/"results"
            parent=root/t.PARENT/"results"
            out.mkdir(parents=True)
            parent.mkdir(parents=True)
            weights={"norm":"u","qkvz":"v","ba":"w"}
            cfg=dict(weights=[weights]*4)
            opt=NS(out=out,pin="trial")
            auditfile=here/"tw27-place-audit.json"
            auditfile.write_text("{}",encoding="ascii")
            def worker(i):
                return out/f"rank-{i}.jsonl"
            def write(i,pid):
                x,y=synthetic(i)
                h=head(opt.pin,i,weights)
                h["worker"]=pid
                worker(i).write_bytes(json.dumps(dict(x,head=h)).encode())
                (parent/worker(i).name).write_bytes(b"{}\n"+json.dumps(y).encode())
            for i in range(4):
                write(i,i+101)
            # The manifest lives alongside the tool. Keep the synthetic owner separate.
            def manifest():
                receipt=seal(out.parent)
                path=root/"owner.evidence"
                (here/path.name).write_bytes(path.read_bytes())
                return receipt
            receipt=manifest()
            with patch.object(t,"HERE",here),patch.object(t.base,"audit",return_value={}) as prior, \
                 patch.object(t.emb,"_ranges",return_value=None), \
                 patch.object(strict24,"weight_hashes",return_value=weights):
                report=t.audit(opt,cfg)
                self.assertEqual(prior.call_args.args[0].receipt,t.RECEIPT)
                self.assertEqual(report["receipt"],receipt)
                self.assertEqual(report["reverse_repeats"],72)
                self.assertEqual(report["totals"]["original"],dict(qkv=8,z=8))
                self.assertEqual(report["totals"]["offset_7700"],dict(qkv=0,z=8))
                self.assertEqual(report["totals"]["height_62"],dict(qkv=8,z=0))
                self.assertEqual(report["matching_qkv_and_z"]["7700_20"],["7700_20"])
                self.assertNotIn("7168_62",report["matching_qkv_and_z"]["574_62"])
                self.assertTrue(report["projection_only"])
                self.assertFalse(report["formal"] or report["service_cause_proven"])
                auditfile.write_text('{"tampered":true}',encoding="ascii")
                with self.assertRaisesRegex(ValueError,"parent audit"):
                    t.audit(opt,cfg)
                auditfile.write_text("{}",encoding="ascii")
                write(3,101)
                with self.assertRaisesRegex(ValueError,"evidence drift"):
                    t.audit(opt,cfg)
                manifest()
                with self.assertRaisesRegex(ValueError,"ranks"):
                    t.audit(opt,cfg)
                worker(0).write_bytes(worker(1).read_bytes())
                manifest()
                with self.assertRaisesRegex(ValueError,"worker binding"):
                    t.audit(opt,cfg)


if __name__=="__main__":
    unittest.main()
