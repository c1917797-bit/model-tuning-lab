"""Synthetic CPU-only negative controls for strict24. No model or device needed."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import strict24 as s


def h(k):
    return sha256(k.encode()).hexdigest()


def value(record):
    return {f:d["sha"] for f,d in record.items()}


def build():
    dims=set((*s.base.INPUTS,*s.base.DOWN,*s.SWITCH,"kernel_initial","written","core",
              "unit_q","unit_k","conv_in_state","conv_input"))
    native={f:h(f) for f in dims}
    native.update(conv_input=native["qkv"],written=native["final"],
                  kernel_initial=native["initial"],core=native["fla_out"])
    changed=dict(native,ba=h("baR"),b=h("bR"),g=h("gR"),
                 final=h("finalR"),written=h("finalR"),fla_out=h("outR"),core=h("outR"))
    ends={side:{f:dict(sha=v) for f,v in d.items()} for side,d in zip(s.AR,(native,changed))}
    proj={k:{f:v for f,v in value(d).items() if f in s.base.INPUTS or k=="A" and f in s.base.DOWN}
          for k,d in ends.items()}
    sw={k:{f:value(ends[k[1]])[f] for f in s.SWITCH} for k in ("AA","AR","RR")}
    bits=dict(A=native["ba"],R=changed["ba"],solo=native["ba"])
    methods={k:dict(sha256=dict(bits),invariant=False,matches_A=True,matches_R=True,
                    matches_solo=True,matches_both=True,invariant_and_matches_both=False,
                    checks={arm:dict(values=0,rows=0,first=None,a_values=0,b_values=0) for arm in bits})
             for k in s.METHODS}
    stable=dict(native=bits,native_invariant=False,padded_columns=128,methods=methods,
                grid=dict(rows=64,blocks=2,left=0,right=0))
    key,start=s.tail.TARGET
    row=dict(key=key,index=s.base.comp.st.prev.KEYS.index(key),start=start,q=128,loc=[[3,131],[5,140]])
    cube={a+b+c:{**{f:value(ends[a])[f] for f in s.QKV},
                   **{f:value(ends[b])[f] for f in (*s.GATES,*s.OUT)},
                   "initial":value(ends[c])["initial"]} for a in s.AR for b in s.AR for c in s.AR}
    projection={k:{f:native[f] for f in ("qkv","z")} for k in s.base.interventions(row["loc"])}
    tail=dict(cube=cube,prior_conv=native["conv_in_state"],projection=projection)
    return dict(row=row,switch=sw,project=proj,ba=bits,stable=stable,tail=tail),ends


class Strict(unittest.TestCase):
    def setUp(self):
        self.event,self.ends=build()
        self.old=dict(matched=True,sufficient=True,tail=dict(qualified=True))

    def test_strict_gate_and_counterfactual(self):
        out=s.qualify(self.event,self.ends,self.old,True)
        self.assertTrue(out["strict_sufficient"])
        self.assertEqual(out["effects"],["fla_out","final"])
        self.assertTrue(out["tail"]["qualified"])
        self.assertEqual(out["tail"]["single_factor_reproduces_R"],
                         dict(RAA=[],ARA=["fla_out","final"],AAR=[]))
        self.assertTrue(out["stable"]["bmm64"]["both"])
        self.assertFalse(out["stable"]["bmm64"]["invariant"])
        json.dumps(out,allow_nan=False)

    def test_equal_ba_equal_gates_cannot_attribute_output_drift(self):
        e=self.event
        e["row"]["key"]="request-30"
        for k in ("a","b","ba","g","beta"):
            self.ends["R"][k]=self.ends["A"][k]
            if k in s.GATES:
                for branch in ("AR","RR"):
                    e["switch"][branch][k]=e["switch"]["AA"][k]
            else:
                e["project"]["R"][k]=e["project"]["A"][k]
        bits=e["ba"]
        bits["R"]=bits["A"]
        e["stable"]["native_invariant"]=True
        for method in e["stable"]["methods"].values():
            method.update(invariant=True,invariant_and_matches_both=True,sha256=bits)
        result=s.qualify(e,self.ends,self.old,True)
        self.assertFalse(result["strict_sufficient"])
        self.assertIn("no_BA_change",result["reasons"])
        self.assertIn("no_gate_change",result["reasons"])

    def test_missing_or_different_inputs(self):
        for f in ("norm_in","z","ba","qkv","a","b"):
            ends=deepcopy(self.ends)
            ends["A"].pop(f)
            out=s.qualify(self.event,ends,self.old,True)
            self.assertFalse(out["strict_sufficient"] or out["tail"]["qualified"])
            self.assertIn("missing_A_"+f,out["reasons"])
        for f in ("v","kernel_initial","initial","written","unit_q","conv_in_state"):
            ends=deepcopy(self.ends)
            ends["R"][f]["sha"]=h("other")
            out=s.qualify(self.event,ends,self.old,True)
            self.assertFalse(out["strict_sufficient"],f)
        out=s.qualify(self.event,self.ends,self.old,False)
        self.assertIn("unverified_carry",out["reasons"])
        self.assertFalse(out["tail"]["qualified"])

    def test_missing_corner_or_mixed_inputs(self):
        cube=self.event["tail"]["cube"]
        copy=deepcopy(cube)
        cube["AAA"].pop("q")
        with self.assertRaisesRegex(ValueError,"hash inventory"):
            s.factorial(self.event,self.ends,[])
        self.event["tail"]["cube"]=copy
        copy["AAR"]["beta"]=h("wrong")
        copy["ARA"]["initial"]=h("wrong")
        copy["RAA"]["q"]=h("wrong")
        result=s.factorial(self.event,self.ends,[])
        self.assertFalse(result["qualified"])
        self.assertEqual(set(result["reasons"]),{"AAR_g","ARA_initial","RAA_q"})
        copy.pop("RAA")
        with self.assertRaisesRegex(ValueError,"cube inventory"):
            s.factorial(self.event,self.ends,[])

    def test_hidden_output_perturbation_and_methods(self):
        self.event["tail"]["cube"]["ARA"]["final"]=h("drift")
        self.assertFalse(s.factorial(self.event,self.ends,[])["qualified"])
        self.event["stable"]["methods"]["pad128"]["invariant"]=True
        with self.assertRaisesRegex(ValueError,"classification"):
            s.stability(self.event)

    def test_carry(self):
        prev=deepcopy(self.event)
        prev["row"]["start"]-=128
        old=deepcopy(self.ends)
        for side in s.AR:
            old[side]["final"]=old[side]["written"]=self.ends[side]["initial"]
            old[side]["conv_out_state"]=self.ends[side]["conv_in_state"]
            prev["switch"][side*2]["final"]=self.ends[side]["initial"]["sha"]
        self.assertTrue(s.carry((prev,old),self.event,self.ends))
        prev["switch"]["RR"]["final"]=h("other")
        self.assertFalse(s.carry((prev,old),self.event,self.ends))
        self.assertFalse(s.carry(None,self.event,self.ends))

    def test_rank_shards_and_worker(self):
        with tempfile.TemporaryDirectory() as work,patch.multiple(
                s.emb,HIDDEN=1,KEY_WIDTH=4,VALUE_WIDTH=4,HEADS=4,VOCAB=8):
            path=Path(work)/"shard"
            data=bytes(range(100))
            path.write_bytes(data)
            info={k:NS(path=path,offset=n,identity=s.emb._stat(path))
                  for k,n in dict(norm=0,qkv=2,z=26,b=34,a=42).items()}
            bound=s.weight_hashes(info,2)
            self.assertEqual(bound["qkvz"],sha256(b"".join(data[i:i+2] for i in [6,14,22,30])).hexdigest())
            self.assertEqual(bound["ba"],sha256(data[38:40]+data[46:48]).hexdigest())
            meta=dict(rank=2,index=s.emb.INDEX,tp=4,formats=dict(norm=2,qkvz=2,ba=2),
                      norm="torch.ops._C_ascend.npu_gemma_rms_norm",eps=1e-6,
                      order=["q","k","v","z","b","a"],gemm="torch.nn.functional.linear",
                      weight_sha256=bound)
            head=dict(worker=1,rank=2,physical=4,pin="pin",model=meta,native=dict(pinned=s.conv24.SOURCES))
            s.worker(head,2,"pin",bound)
            with self.assertRaisesRegex(ValueError,"worker identity"):
                s.worker(head,3,"pin",bound)
            with self.assertRaisesRegex(ValueError,"rank model"):
                s.worker(head,2,"pin",dict(bound,norm=h("bad")))


if __name__=="__main__":
    unittest.main()
