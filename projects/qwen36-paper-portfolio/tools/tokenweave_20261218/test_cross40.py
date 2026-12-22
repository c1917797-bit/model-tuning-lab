"""CPU-only synthetic controls using the actual local40/replay36 call chain."""
from hashlib import sha256
import inspect
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch as t

import cross40 as c
import replay36 as r


def cuts(ns,offset):
    rows = []
    s = 0
    for n in ns:
        rows.append(dict(start=s,q=n,offset=offset,native_height=n+offset,split=False))
        s += n
    return rows


class Cross(unittest.TestCase):
    def setUp(self):
        self.addCleanup(t.set_num_threads,t.get_num_threads())
        t.set_num_threads(1)
        self.a,self.b = cuts((8,4),0),cuts((4,8),1)

    def test_geometry_and_host_binding(self):
        path = Path(c.base.__file__)
        self.assertEqual(sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest(),c.LOCAL)
        for seq in (self.a,self.b):
            c.geometry(seq,12)
        for name,value in (("start",9),("offset",1),("split",True),("q",0)):
            with self.assertRaisesRegex(ValueError,"interval"):
                c.geometry([self.a[0],dict(self.a[1],**{name:value})],12)
        with self.assertRaisesRegex(ValueError,"incomplete"):
            c.geometry(self.a,13)

    def test_gate_spans_and_signed_zero(self):
        x = t.arange(12*12,dtype=t.float32).reshape(12,12)
        x[7,3] = -0.
        def part(s,n):
            return dict(start=s,qlen=n,g=x[s:s+n],beta=x[s:s+n].bfloat16())
        source = [part(i,4) for i in (0,4,8)]
        target = part(2,8)
        out = c.recut(t,r,source,target)
        for key in ("g","beta"):
            self.assertTrue(t.equal(out[key].view(t.uint8),target[key].view(t.uint8)))
            self.assertNotEqual(out[key].data_ptr(),target[key].data_ptr())
        with self.assertRaisesRegex(ValueError,"gap"):
            c.recut(t,r,source[1:],target)
        with self.assertRaisesRegex(ValueError,"incomplete"):
            c.recut(t,r,source[:2],target)
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            x[4,0] = float("nan")
            c.recut(t,r,source,target)

    def execute(self,dependent=False,poison=False):
        calls = []
        def project(ids,offset,total):
            n = len(ids)
            self.assertEqual(n+offset,total)
            z = {k:t.zeros((n,r.WIDTH[k]),dtype=t.bfloat16)
                 for k in ("norm_in","qkv","z","ba")}
            if offset and ids[0]==0:
                z["ba"][0,12:] = 1
            z.update(b=z["ba"][:,:12],a=z["ba"][:,12:])
            return z
        def conv(qkv,b,a,state,w):
            n = len(qkv)
            u = qkv.reshape(1,n,20,128)
            return dict(q=u[:,:,:4],k=u[:,:,4:8],v=u[:,:,8:],
                        g=a.float()[None],beta=b[None],conv_out_state=qkv[:3].clone())
        def fla(**kw):
            g = kw["g"]
            n = g.shape[1]
            self.assertEqual(kw["prebuilt_meta"],[0,n])
            self.assertEqual(tuple(kw["q"].shape),(1,n,4,128))
            state = kw["initial_state"]
            calls.append((n,float(state[0,0,0,0])))
            # A change in segment count can affect the recurrence separately
            # from a persistent difference in g. Mutate the *private* seed.
            z = g.cumsum(1) + state[:,:,:,0][:,:,0][:,None,:] + int(dependent)
            if poison and len(calls)>4:
                z += 1
            state.copy_(z[:,-1,:,None,None].expand_as(state))
            return z[...,None].expand(-1,-1,-1,128).bfloat16(),state
        m = NS(project=project,gemm=lambda x,w,b:x[:,:1].expand(len(x),5120).clone())
        gdn = NS(DeviceOperator=NS(fla_gdn_prefill=fla),_get_fla_gdn_prefill_op=lambda:True)
        models = m,None,lambda _,s,d,**kw:s.tolist(),gdn,lambda x,z:x+z,None
        ids = list(range(12))
        anchors = {}
        for p in ids:
            value = 1+int(dependent)*(1+int(p>=4))
            anchors[p] = tuple(r.fingerprint(np.full(w,value,dtype=np.float32).view(
                np.uint32).__rshift__(16).astype(np.uint16)) for w in (1536,5120))
        # Reduce only the synthetic prompt bound. Preserve the parent block
        # rendering, trace, ABI checks and actual anchor comparison.
        get = inspect.getsource
        src = get(c.base.compare).replace("65536","12")
        ns = dict(vars(c.base))
        exec(compile(src,"<test-native>","exec"),ns)
        args = t,r,models,ids,[self.a,self.b],anchors
        with patch.object(r.r.conv24,"replay",side_effect=conv):
            prior = ns["compare"](*args)
            self.assertEqual(len(calls),4)
            calls.clear()
            with patch.object(inspect,"getsource",lambda obj:src if obj is c.base.compare else get(obj)):
                out = c.run(*args,prior)
        self.assertEqual(len(calls),12)
        self.assertEqual([n for n,_ in calls].count(4),6)
        return out

    def test_independent_states_and_native_controls(self):
        out = self.execute()
        self.assertTrue(out["diagonal_bitwise_controls"])
        self.assertEqual(out["blocks"],dict.fromkeys(c.ARMS,2))
        self.assertEqual(len(out["pairs"]),6)
        for key,stats in out["pairs"].items():
            left,right = key.split("_")
            n = 0 if left[0]==right[0] else 12
            self.assertEqual(stats["rows"],n)
            self.assertEqual(stats["words"],n*1536)
            self.assertEqual(stats["states"][0],[0,0])
            self.assertEqual(stats["states"][-1],[12,12*128*128 if n else 0])
            self.assertEqual(len(stats["states"]),3 if left[1]==right[1] else 2)
        self.assertNotIn("tensor",json.dumps(out))

    def test_boundary_effect_and_bad_control(self):
        out = self.execute(dependent=True)
        for pair in ("AA_AR","RA_RR"):
            m = out["pairs"][pair]
            self.assertEqual((m["first"],m["rows"],m["states"][-1]),(4,4,[12,0]))
        with self.assertRaisesRegex(ValueError,"diagonal control"):
            self.execute(poison=True)

    def test_incomplete_trajectories(self):
        with self.assertRaisesRegex(ValueError,"four trajectories"):
            c.compare({},12)
        with self.assertRaisesRegex(ValueError,"trajectory coverage"):
            c.compare({k:iter(()) for k in c.ARMS},12)


if __name__=="__main__":
    unittest.main()
