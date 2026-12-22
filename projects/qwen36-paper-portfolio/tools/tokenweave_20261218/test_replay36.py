"""Synthetic controls for request-22, independent of vLLM and Ascend."""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch as t
import replay36 as r

H = "a"*64
J = "b"*64


def fixture():
    case = dict(key="request-22",anchors=r.ANCHORS,positions=list(range(14915,14947)),
                blocks={},observations={})
    docs = [[dict(rank=i,physical=i+2,pin=H,hccl="true",pid=100+i,
                  torch="cpu",torch_npu="mock",stack=["0.30.0","0.30.0"])] for i in range(4)]
    for side in r.ARMS:
        blocks,obs = [],{}
        s = 0
        for step,n in enumerate([7168]*9+[896,128],1):
            split = side=="B" and step in (3,4)
            anchors = [p for p in r.ANCHORS if s<=p<s+n]
            b = dict(start=s,q=n,total=7180,step=step,offset=8,slot=1,width=3,split=split,
                     native_height=None if split else 7180,anchors=anchors,
                     geometry_source="target" if anchors else "other_request")
            blocks.append(b)
            for p in anchors:
                piece,j,h = r.point(b,p)
                loc = dict(step=step,slot=1,row=8+p-s,start=s,q=n,total=7180,
                           split=split,length=h,piece=piece,local=j)
                obs[str(p)] = dict(inputs=[H]*4,local_sums=[H]*4,reduced=H,loc=loc)
            s += n
        case["blocks"][side] = blocks
        case["observations"][side] = obs
    for b in case["blocks"]["B"]:
        s,n = b["start"],b["q"]
        state = dict(fla_last=H,conv_last=H,conv_in=H if s else None,
                     fla_in=H if s else r.digest(bytes(12*128*128*4)))
        anchors = {str(p):dict(x=H,local=H,reduced=H) for p in b["anchors"]}
        fields = list(r.WIDTH)+(list(r.CONTROLS) if b["split"] else [])
        compare = {k:dict(first=None,rows=0,words=0,examples=[],forecast=[],hashes=[H,H])
                   for k in fields}
        repeat = dict(A=H,B=H)
        if b["split"]:
            repeat["Bflat"] = H
        for doc in docs:
            doc.append(dict(start=s,q=n,compare=deepcopy(compare),repeat=repeat.copy(),
                            anchors={k:deepcopy(anchors) for k in r.ARMS},
                            state={k:state.copy() for k in r.ARMS}))
    return case,docs


class Receipts(unittest.TestCase):
    def setUp(self):
        self.case,self.docs = fixture()

    def judge(self):
        return r.judge(self.case,self.docs,H)

    def test_exact_and_reconstructed_difference_are_distinct(self):
        v = self.judge()
        self.assertTrue(v["full_equal"] and v["split_control_equal"])
        self.assertEqual(v["checks"]["A_x"],12*4)
        self.assertEqual(v["checks"]["B_reduced"],12*4)
        self.assertEqual(v["split_control_rows"],14336)
        for doc in self.docs:
            frame = doc[3]
            frame["compare"]["reduced"].update(first=[14915,4],rows=1,words=2,examples=[14915],
                                               forecast=[14915],hashes=[H,J])
            frame["compare"]["flat_reduced"]["hashes"] = [J,J]
            frame["repeat"].update(B=J,Bflat=J)
        v = self.judge()
        self.assertTrue(v["reconstruction_valid"] and v["split_control_equal"])
        self.assertFalse(v["full_equal"] or v["formal"] or v["numerical_approval"])
        self.assertEqual(v["metrics"]["reduced"],
                         dict(first=[14915,4,0],words=2,rows=1,forecast=[14915]))

    def test_missing_anchor_state_carry_and_rank(self):
        self.docs[0][1]["anchors"]["B"]["0"]["x"] = J
        self.docs[1][11]["repeat"]["A"] = J
        result = self.judge()
        self.assertFalse(result["reconstruction_valid"] or result["full_equal"])
        self.assertEqual(result["failures"],[["B_x",0,0],["repeat",1,65408]])
        self.docs[0][2]["state"]["B"]["conv_in"] = J
        with self.assertRaisesRegex(ValueError,"carry"):
            self.judge()
        self.docs[0][2]["state"]["B"]["conv_in"] = H
        self.docs[0][11]["anchors"]["A"].pop("65535")
        with self.assertRaisesRegex(ValueError,"observed"):
            self.judge()
        self.docs.pop()
        with self.assertRaisesRegex(ValueError,"rank"):
            self.judge()

    def test_reject_partial_or_misplaced_prefix(self):
        self.case["observations"]["B"]["21503"]["loc"]["local"] += 1
        with self.assertRaisesRegex(ValueError,"geometry"):
            self.judge()
        self.case["blocks"]["A"].pop()
        with self.assertRaisesRegex(ValueError,"incomplete"):
            self.judge()


class Computation(unittest.TestCase):
    def setUp(self):
        self.addCleanup(t.set_num_threads,t.get_num_threads())
        t.set_num_threads(1)

    def test_permutation_and_word_abi(self):
        import probe23
        for n in (7168,7180,7314,8064):
            pieces,inv = r.order(n)
            host = probe23.inverse(n)
            self.assertEqual(len(inv),n)
            for i,ids in enumerate(pieces):
                self.assertEqual([host[j] for j in ids],[(i,k,len(ids)) for k in range(len(ids))])
        x = t.zeros((2,3),dtype=t.bfloat16)
        y = x.clone()
        y[1,2] = -0.0
        d = r.contrast(r.words(t,x,2,3),r.words(t,y,2,3),14914,[14915])
        self.assertEqual((d["first"],d["words"],d["forecast"]),([14915,2],1,[14915]))
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            r.words(t,y.float().fill_(float("inf")),2,3)

    def test_split_gemm_and_reduction_order(self):
        x = t.arange(6).reshape(6,1).bfloat16()
        seen = []
        def gemm(z,w,bias):
            seen.append(z.flatten().tolist())
            return z.expand(len(z),5120).clone()
        with patch.object(r,"order",return_value=(([4,1],[2,5],[0,3]),[4,1,2,5,0,3])):
            local,reduced,repeat = r.project(t,NS(all_reduce=lambda z:z.add_(1)),NS(gemm=gemm),
                                             None,x,True)
        self.assertEqual(seen,[[4,1],[2,5],[0,3]])
        self.assertTrue(t.equal(local[:,:1],x) and t.equal(reduced,local+1)
                        and t.equal(reduced,repeat))

    def test_independent_recurrences_and_observation(self):
        seen = []
        def project(ids,offset,total):
            self.assertEqual((len(ids),offset,total),(4,1,6))
            return {k:t.full((4,r.WIDTH[k] if k in r.WIDTH else 12),ids[0],dtype=t.bfloat16)
                    for k in ("norm_in","qkv","z","b","a","ba")}
        def replay(qkv,b,a,state,weight):
            c = {k:t.zeros((1,4,r.WIDTH[k]),dtype=t.bfloat16) for k in ("q","k","v","g","beta")}
            seen.append(None if state is None else float(state[0,0]))
            c["conv_out_state"] = qkv[:3].clone()
            return c
        def fla(**kw):
            s = kw["initial_state"]
            self.assertEqual(tuple(s.shape),(1,12,128,128))
            self.assertEqual(kw["prebuilt_meta"],[0,4])
            s.add_(1)
            return t.zeros((1,4,12,128),dtype=t.bfloat16),s
        m = NS(project=project,gemm=lambda x,w,b:x[:,:1].expand(len(x),5120).clone())
        gdn = NS(DeviceOperator=NS(fla_gdn_prefill=fla),_get_fla_gdn_prefill_op=lambda:True)
        loaded = (m,None,lambda _,s,d,**kw:s.tolist(),gdn,lambda x,z:x+z,None)
        b = dict(start=0,q=4,offset=1,total=6,split=False,native_height=6,anchors=[0])
        def advance(ids,previous):
            return r.block(t,NS(all_reduce=lambda x:x.mul_(2)),loaded,ids,b,previous)
        with patch.object(r.r.conv24,"replay",side_effect=replay):
            a,left = advance([1]*8,None)
            other,right = advance([2]*8,None)
            report = r.observe(t,a,other,b,[])
            self.assertEqual(report["compare"]["reduced"]["first"],[0,0])
            self.assertEqual(report["repeat"]["A"],report["compare"]["reduced"]["hashes"][0])
            b.update(start=4,anchors=[])
            a,left = advance([1]*4+[3]*4,left)
            other,right = advance([2]*4+[4]*4,right)
            self.assertTrue((a["fla_in"]==1).all() and (left[1]==2).all())
            self.assertTrue((left[0]==3).all() and (right[0]==4).all())
            self.assertEqual(seen,[None,None,1.,2.])


if __name__=="__main__":
    unittest.main()
