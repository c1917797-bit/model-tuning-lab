"""Synthetic CPU controls. No model pages, requests or NPU access."""
from copy import deepcopy
from types import ModuleType,SimpleNamespace as NS
import unittest
from unittest.mock import patch

import kv29 as s
import open28
import q32free27
from test_witness29 import report
try:
    import torch
except ImportError:
    torch=None

ERRORS=(ValueError,RuntimeError,AssertionError)


def logical():
    parts=dict(history="1"*64,target="2"*64,draft="3"*64)
    return dict(block_size=128,active_pages=260,active_last=122,slot=11,rows=[22,23],
                history_tokens=33272,tokens=33274,scale=0.0625,same_stream=True,table_unchanged=True,
                mask_dtype="torch.bool",mask="4"*64,triangular=True,page_map="5"*64,
                key=parts.copy(),value=parts.copy(),versions_before=[None]*4,versions_after=[None]*4)


def fixture():
    x,y=["1"*64]*25,["2"*64]*25
    r=report(x,y)
    for i in range(2):
        r["score_calls"][i]["logical_kv"]=logical()
    row=dict(hidden="a"*64,logits="b"*64,choice="c"*64)
    return dict(kv_layers=[3,7],complete=True,geometry_match=True,inputs_sha256="7"*64,
                device_bound=True,reductions_agree=True,focus=[row,row],
                ranks=[deepcopy(s.verify(r,x,y)) for _ in range(4)])


class Compare(unittest.TestCase):
    def test_select_rows_and_mapping(self):
        a,b=fixture(),fixture()
        pair=b["ranks"][3]["layers"]
        pair[0]["logical_kv"]["page_map"]="f"*64
        pair[0]["score"][1]="e"*64
        pair[1]["score"][0]="e"*64
        pair[1]["query"][1]="d"*64
        pair[1]["logical_kv"]["key"]["draft"]="d"*64
        out=s.compare(a,b)
        self.assertTrue(out["comparable"])
        self.assertFalse(out["all_visible_inputs_equal"])
        self.assertFalse(out["layers"][0]["ranks"][3]["page_map_equal"])
        self.assertTrue(out["layers"][0]["comparable"])
        self.assertFalse(out["layers"][1]["comparable"])
        self.assertEqual([(x["physical"],x["layer"],x["flat"],x["whole_pair_comparable"])
                          for x in out["same_input_score_differences"]],[(5,3,23,True),(5,7,22,False)])
        self.assertIsNone(out["layers"][1]["ranks"][3]["rows"][1]["score_equal"])
        pair[1]["logical_kv"]["value"]["history"]="e"*64
        self.assertEqual(len(s.compare(a,b)["same_input_score_differences"]),1)

    def test_refuse_missing_or_ambiguous_evidence(self):
        a,b=fixture(),fixture()
        layer=b["ranks"][0]["layers"][0]
        layer["logical_kv"]["versions_after"][0]=2
        layer["logical_kv"]["versions_before"][0]=1
        self.assertFalse(s.compare(a,b)["layers"][0]["comparable"])
        a["inputs_sha256"]="f"*64
        self.assertFalse(s.compare(a,b)["comparable"])
        x,y=["1"*64]*25,["2"*64]*25
        r=report(x,y)
        with self.assertRaises(ERRORS):
            s.verify(r,x,y)
        for i in range(2):
            r["score_calls"][i]["logical_kv"]=logical()
        r["score_calls"][0]["logical_kv"]["key"].pop("history")
        with self.assertRaises(ERRORS):
            s.verify(r,x,y)

    def test_nontriangular_mask_needs_whole_pair(self):
        a,b=fixture(),fixture()
        for x in (a,b):
            x["ranks"][1]["layers"][1]["logical_kv"]["triangular"]=False
        b["ranks"][1]["layers"][1]["logical_kv"]["value"]["draft"]="d"*64
        rows=s.compare(a,b)["layers"][1]["ranks"][1]["rows"]
        self.assertFalse(any(x["comparable"] for x in rows))


@unittest.skipIf(torch is None,"CPU torch unavailable")
class Site(unittest.TestCase):
    def test_page_order_and_padding(self):
        torch.set_num_threads(1)
        m=ModuleType("mock_site")
        exec(s.render(open28.render("1"*64)),m.__dict__)
        self.assertFalse(hasattr(m,"_fia_controls26"))
        q=torch.zeros(25,6,256,dtype=torch.bfloat16)
        k=torch.zeros(260,128,256,dtype=q.dtype)
        v=k.clone()
        k[0,0,9]=1
        k[259,120,0]=2
        table=torch.arange(260,dtype=torch.int32).repeat(13,1)
        mask=torch.triu(torch.ones(2048,2048,dtype=torch.bool),1)
        kw=dict(query=q,key=k,value=v,block_size=128,scale=0.0625,
                block_table=table,atten_mask=mask,sparse_mode=3,input_layout="TND",
                num_heads=6,num_key_value_heads=1,actual_seq_lengths=list(range(2,25,2))+[25],
                actual_seq_lengths_kv=m._KV29)
        stream=object()
        def run(layer):
            cell=m._hold_kv29(torch,kw,(q,None),layer)
            return m._finish_kv29(torch,cell)
        with patch.object(torch,"npu",NS(current_stream=lambda:stream),create=True):
            self.assertNotIn("logical_kv",run(11))
            a=run(3)
            self.assertTrue(s._valid(a["logical_kv"]))
            self.assertTrue(a["logical_kv"]["triangular"])
            table[11,:2]=torch.tensor([1,0])
            k[[0,1]]=k[[1,0]]
            k[259,122:]=float("nan")
            b=run(3)
            self.assertNotEqual(a["logical_kv"]["page_map"],b["logical_kv"]["page_map"])
            self.assertEqual(s._diff(a,b),[])
            v[259,121,0]=1
            c=run(3)
            self.assertEqual(s._diff(a,c),["value.draft"])
            self.assertEqual(s._diff(a,c,0),[])
            table[11,0]=260
            with self.assertRaises(ERRORS):
                run(7)
            table[11,0]=0
            with self.assertRaises(ERRORS):
                run(7)

    def test_deferred_map_change(self):
        mod=ModuleType("mock")
        exec(s.render(q32free27.render("1"*64)),mod.__dict__)
        table=torch.arange(260,dtype=torch.int32)
        ids=table.clone()
        table[5]=20
        held=(128,33274,(range(260),range(260),None,table),[None]*4,ids,3)
        with patch.object(torch,"npu",NS(current_stream=lambda:3),create=True):
            with self.assertRaises(ERRORS):
                mod._describe_kv29(torch,held)


if __name__=="__main__":
    unittest.main()
