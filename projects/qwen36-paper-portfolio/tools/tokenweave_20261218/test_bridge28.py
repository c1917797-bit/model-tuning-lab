"""Synthetic audit controls for locating propagation across ranks."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import bridge28 as b


def trace(begin):
    result=[]
    for rank in range(4):
        layers=list(range(3,64,4))
        snaps=[dict(layer=i,slot=11,output_pairs=["same"]*6,
                    snapshots=[dict(query=0,query_pair=0,positions=0,block_table=0,target_blocks=0,
                                    key=dict(target=0,draft=0),value=dict(target=0,draft=0),
                                    meta=dict(kv_start=begin))]) for i in layers]
        scores=[dict(full=["same"]*6,single=["x"]*2,repeats=[0]*5) for i in layers]
        projs=[dict(height=25,layer=i,kind=k,input=1,local=2,after=3)
               for i in range(64) for k in ("o","down")]
        result.append(dict(rows=[1,2],dispatch26=dict(drift28=snaps,score_calls=scores,projections=projs)))
    return result,dict(measured_exact=31,differences={})


class Bridge(unittest.TestCase):
    def test_change_and_rejection(self):
        old=trace(32960)
        new=trace(0)
        for i,x in enumerate(new[0]):
            p=x["dispatch26"]["projections"][110]
            p["after"]=4
            if i==1:
                p["input"]=5
                p["local"]=6
                x["dispatch26"]["drift28"][13]["output_pairs"]=["alternate"]*6
        with patch.object(b,"load",side_effect=[old,new]):
            s=b.measure(None)
        self.assertEqual(s["ranks"][0]["first_two_projection_changes"],[[55,"o",["after"]]])
        self.assertEqual(s["ranks"][1]["slot11_changes"],[55])
        self.assertFalse(s["full_prior_prefix_compared"])
        for x in ("rows","slot","prefix"):
            broken=deepcopy(new)
            cell=broken[0][3]["dispatch26"]["drift28"][13]
            if x=="slot":
                cell["slot"]=5
            elif x=="prefix":
                cell["snapshots"][0]["meta"]["kv_start"]=20
            else:
                broken[0][3]["rows"]=[2,1]
            with patch.object(b,"load",side_effect=[old,broken]),self.assertRaises(ValueError):
                b.measure(None)
