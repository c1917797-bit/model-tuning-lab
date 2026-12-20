"""Independent negative controls for gate25. CPU-only and no serving data."""
from copy import deepcopy
from hashlib import sha256
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import sys
import gate25 as g

try:
    import torch as t
except ImportError:
    t=None


def h(name):
    return sha256(name.encode()).hexdigest()


def synthetic():
    key,start,rank=g.FOCUS
    n=7168
    row=dict(key=key,start=start,loc=[[20,7188],[18,7186]],q=n)
    log={}
    paths=[]
    arms={}
    prev={}
    for side,(d,m) in zip(g.SIDES,row["loc"]):
        fields={k:h("base"+k) for k in g.KEYS}
        for k in ("ba","g","fla_out","final"):
            fields[k]=h(k+side)
        up={k:h(k) for k in g.UP}
        if side=="R":
            up["a"]=h("other_a")
        data={k:dict(sha=v) for k,v in {**fields,**up}.items()}
        data["conv_in_state"]={"sha":h("carry")}
        for k,v in (("initial","kernel_initial"),("qkv","conv_input"),
                    ("final","written"),("fla_out","core")):
            data[v]=data[k]
        log[side]={(key,start):dict(data=data,q=n,offset=d)}
        paths.append([dict(q=n,start=start,total=m,offset=d)])
        arms[side]=dict(upper=up,conv_in=h("carry"),arms={
            k:dict(hashes=dict(fields),geometry=list(g.row25.policy(k,d,m,n))) for k in g.MODES})
        prev[side]=dict(upper={"conv_out_state":h("carry")},arms={
            k:dict(hashes={"final":fields["initial"]}) for k in g.MODES})
    cmp={"requests":{key:{"ranks":[None,dict(paths=paths)]}}}
    changes={k:dict(values=0,heads=[],first=None) for k in g.KEYS}
    changes["ba"]=dict(values=1,heads=[14],first=[2669,14])
    changes["g"]=dict(values=1,heads=[2],first=[2669,2])
    changes["fla_out"]=dict(values=2,heads=[2],first=[2671,2,31])
    changes["final"]=dict(values=1,heads=[2],first=[2,4,125])
    delta=dict(native=changes,changes={k:{v:dict(unexpected=0,neither=0) for v in g.KEYS}
                                      for k in g.MODES[1:]})
    record=dict(row=row,sides=arms,delta=delta)
    prior=dict(row=dict(start=start-n,q=n),sides=prev)
    return record,rank,log,cmp,prior


class Gate(unittest.TestCase):
    def test_strict_separate_from_stability(self):
        args=synthetic()
        r=g.audit_row(*args)
        self.assertTrue(r["localized"])
        self.assertFalse(r["policies"]["native"]["stable"])
        self.assertTrue(r["policies"]["native"]["matches_both"])
        s=args[0]["sides"]
        s["R"]["arms"]["roll4"]["hashes"]=dict(s["A"]["arms"]["native"]["hashes"])
        r=g.audit_row(*args)["policies"]["roll4"]
        self.assertTrue(r["converged_A"])
        self.assertFalse(r["matches_both"])
        self.assertFalse(r["spill"])

    def test_spill_and_own_carry(self):
        args=synthetic()
        item=args[0]["sides"]["R"]["arms"]["roll4"]
        item["hashes"]["beta"]=h("bad")
        r=g.audit_row(*args)["policies"]["roll4"]
        self.assertTrue(r["spill"])
        self.assertEqual(r["collateral"],["beta"])
        item["hashes"]["initial"]=h("drift")
        with self.assertRaisesRegex(ValueError,"FLA carry"):
            g.audit_row(*args)

    def test_alignment_and_origin(self):
        for what in ("start","geometry","service","conv"):
            args=synthetic()
            r=args[0]["sides"]["R"]
            if what=="start":
                args[-1]["row"]["start"]+=1
            if what=="geometry":
                r["arms"]["roll4"]["geometry"][2]=0
            if what=="service":
                r["arms"]["native"]["hashes"]["g"]=h("wrong")
            if what=="conv":
                r["conv_in"]=h("wrong")
            with self.assertRaises(ValueError):
                g.audit_row(*args)

    def test_no_leakage(self):
        for field in ("before","col","beta","other","later"):
            args=synthetic()
            delta=args[0]["delta"]
            original=delta["native"]
            if field=="before":
                original["fla_out"]["first"][0]=2668
            if field=="col":
                original["ba"]["first"][1]=8
            if field=="beta":
                original["beta"]=deepcopy(original["g"])
            if field=="other":
                original["final"]["heads"]=[2,3]
            key,start,rank=g.FOCUS
            self.assertFalse(g.locality(key,start+int(field=="later"),rank,delta))
            self.assertFalse(g.locality("request-25",start,rank,delta))
            self.assertFalse(g.locality(key,start,0,delta))


@unittest.skipIf(t is None,"CPU torch unavailable")
class Hashes(unittest.TestCase):
    def test_inverse(self):
        m=SimpleNamespace(gemm=lambda f,w,b:f[:,:24],weights={"ba":None})
        x=t.arange(8).reshape(8,1).expand(-1,5120)
        for placement in ((18,26,2),(20,28,0),(18,26,0)):
            y=g.remap(t,m,x,placement)
            self.assertTrue(t.equal(y,x[:,:24]))

    def test_shapes_signed_zero(self):
        q=6
        x=dict(ba=t.zeros(q,24),g=t.zeros(q,12),beta=t.zeros(q,12),initial=t.zeros(12,128,128),
               final=t.zeros(12,128,128),fla_out=t.zeros(q,12,128))
        for k in ("ba","beta","fla_out"):
            x[k]=x[k].bfloat16()
        _,a=g.host(t,{k:v.clone() for k,v in x.items()},q)
        x["g"][3,2]=-0.
        x["fla_out"][3,2,17]=-0.
        x["final"][2,2,2]=-0.
        _,b=g.host(t,x,q)
        for k in ("g","fla_out","final"):
            d=g.compare(a[k],b[k],k)
            self.assertEqual(d["heads"],[2])
            self.assertEqual(d["values"],1)
        x["g"][4,2]=float("nan")
        with self.assertRaisesRegex(ValueError,"ABI"):
            g.host(t,x,q)

    def test_cpu_arms_and_carry(self):
        t.set_num_threads(1)
        def project(ids,offset,total):
            n=len(ids)
            z=lambda k:t.zeros(n,k,dtype=t.bfloat16)
            return dict(norm_in=z(5120),ba=z(24),qkv=z(2560),z=z(1536),b=z(12),a=z(12))
        def gates(log,a,b,dt):
            return a.float()[None],b[None]
        def step(qkv,b,a,previous,weights):
            q=t.zeros(1,len(qkv),4,128,dtype=t.bfloat16)
            v=t.zeros(1,len(qkv),12,128,dtype=t.bfloat16)
            rate,beta=gates(None,a,b,None)
            return dict(q=q,k=q,v=v,g=rate,beta=beta,
                        conv_out_state=t.ones(3,2560,dtype=t.bfloat16))
        def fla(**kw):
            return kw["v"],kw["initial_state"]+1
        gdn=SimpleNamespace(_get_fla_gdn_prefill_op=lambda:object(),
                DeviceOperator=SimpleNamespace(fused_gdn_gating=gates,fla_gdn_prefill=fla))
        meta=SimpleNamespace(_build_non_spec_chunked_prefill_metadata=lambda *a,**kw:None)
        m=SimpleNamespace(project=project,gemm=lambda f,w,b:f[:,:24],weights={"ba":None})
        with patch.dict(sys.modules,{"vllm_ascend.ops.gdn_attn_builder":meta}), \
             patch.object(g.conv24,"_native",return_value=gdn),patch.object(g.conv24,"replay",side_effect=step):
            previous=None
            for i in range(2):
                r=dict(start=i*4,q=4,loc=[[0,4],[2,6]])
                event,previous=g.probe(t,m,SimpleNamespace(A_log=None,dt_bias=None),r,[0]*8,previous)
                self.assertEqual(len(previous["R"]),4)
                self.assertEqual(previous["A"]["ceil4"][0,0,0,0].item(),i+1)
                self.assertEqual(event["delta"]["native"]["g"]["values"],0)
