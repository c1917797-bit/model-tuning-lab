"""CPU-only controls for the S127 cross-source tail comparison."""
import json
import unittest
from unittest.mock import patch

import tail127 as t


def h(x):
    return t.sha(str(x).encode())


def synthetic(changes=(),base=100,move=False,alter=None):
    a,b=h("A"),h("B")
    frame=[[[a,33148,2,1],[b,33150,2,1]],[[b,33152,2,1],[a,33149,2,1]]]
    run=dict(layout=frame,names={a:"request-01",b:"request-02"},
             outputs=[[],[]],drafts=[[],[]],selected=[0,1],
             decisions=[{0:(382,False),1:(384,True)},{0:(386,True),1:(383,False)}],
             following=[{0:(1,1),1:(1,0)},{0:None,1:None}],geometry=[],records=[],ranks=[])
    for r in range(4):
        head=dict(schema=41,source=h(base),length=t.Q,rank=r,logical=r,
                  physical=r+2,candidate=base==100,pid=200+r)
        raw,sub=[],[]
        for i,rows in enumerate(frame):
            seq=[]
            for key,_,_,_ in rows:
                first=base+4*(key==b)
                changed=key==b and move and i==1
                first+=int(changed)
                seq.append([[first,first+1],2 if key==b and not changed else 1])
            ids=[int(l%4==3) for l in range(64)]
            groups=[seq,[base+j for j in range(4)]]
            states,parts=[],[]
            for l,k in t.row.LAYERS:
                hashes=[]
                for j,offset in t.row._span(rows,k):
                    key,p,_,_=rows[j]
                    change=(r,i,l,k,len(hashes)) in changes
                    hashes.append(h((key,p+offset,l,k,change)))
                parts.append(hashes)
                states.append([l,k,t.row.SIZE[k]*len(hashes),h(hashes)])
            layout=t.sha(json.dumps([v[:3] for v in rows],separators=(",",":")).encode())
            shared=dict(step=i+1,mode="FULL",replay=1,states=states,layout=layout)
            rec=dict(shared,metadata_groups=ids,sequence=seq,page=128,slots=h(json.dumps(groups)))
            doc=dict(head,schema=64,groups=groups,rows=parts,**shared)
            raw.append(json.dumps(rec))
            if alter and (i,r)==(0,0):
                alter(doc)
            sub.append(json.dumps(doc))
        t.rank_data(run,r,head,raw,sub)
    return run


class Tail(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=synthetic(base=900)

    def test_equal_independent_slots(self):
        result=t.compare(self.a,synthetic())
        self.assertEqual((result["paired_steps"],result["changed_rows"]),(2,0))
        self.assertIsNone(result["first"])
        self.assertTrue(all(not v["paired"] for v in result["targets"]))

    def test_first_rejected_and_first_selected(self):
        b=synthetic([(0,0,5,"ssm",1),(0,0,46,"ssm",3)])
        with patch.object(t,"FOCUS",((1,5,"ssm"),(1,46,"ssm"))):
            result=t.compare(self.a,b)
        first=result["first"]
        self.assertEqual((first["role"],first["request"]),("draft","request-01"))
        self.assertFalse(first["native"]["state_expected"])
        self.assertFalse(first["native"]["matches_next_depth_slot"])
        picked=result["first_expected_ssm"]
        self.assertEqual((picked["request"],picked["request_offset"]),("request-02",1))
        self.assertTrue(picked["B127"]["matches_next_depth_slot"])
        self.assertEqual(picked["native"]["emitted"],2)
        self.assertTrue(picked["next_post"]["all_active"])
        self.assertTrue(picked["all_later_equal"])
        self.assertEqual(picked["first_later_equal_step"],2)
        self.assertEqual(result["targets"][0]["checked"],16)
        self.assertEqual(result["targets"][1]["different"],1)
        self.assertNotRegex(json.dumps(result),r"[0-9a-f]{64}")

    def test_current_drift_survives_reordering(self):
        result=t.compare(self.a,synthetic([(2,0,46,"ssm",0),(2,1,46,"ssm",2)]))
        first=result["first"]
        self.assertEqual(first["request"],"request-01")
        self.assertTrue(first["native"]["state_expected"])
        self.assertFalse(first["next_post"]["current"])
        self.assertTrue(first["next_post"]["draft"])
        self.assertFalse(first["all_later_equal"])
        self.assertIsNone(first["first_later_equal_step"])
        self.assertEqual(result["ssm_expected_and_next_post"],
                         {"selected_next_different":1,"unknown_next_unobserved":1})

    def test_migration_uses_emitted_not_current_depth(self):
        a,b=synthetic(base=800,move=True),synthetic([(0,0,5,"ssm",3)],move=True)
        info=t.compare(a,b)["first"]["native"]
        self.assertEqual((info["emitted"],info["next_depth"]),(2,1))
        self.assertTrue(info["state_expected"])
        self.assertEqual(info["status"],"slot_move_or_depth_change")
        self.assertNotIn("matches_next_depth_slot",info)

    def test_unequal_prefix(self):
        b=synthetic([(0,0,5,"ssm",0),(1,1,46,"ssm",3)])
        b["drafts"][1]=["other"]
        result=t.compare(self.a,b)
        self.assertEqual((result["paired_steps"],result["changed_rows"]),(1,1))
        self.assertFalse(result["first"]["native"]["next_paired"])
        self.assertIsNone(result["first"]["next_post"])
        self.assertEqual(result["stop"],dict(step=2,field="drafts"))

    def test_conv_history_and_kv(self):
        b=synthetic([(1,0,15,"k",0),(1,0,16,"conv",2),(1,1,16,"conv",5)])
        with patch.object(t,"FOCUS",((1,15,"k"),(1,15,"v"),(1,16,"conv"))):
            result=t.compare(self.a,b)
        k,v,conv=result["targets"]
        self.assertEqual((k["different"],v["different"],conv["different"]),(1,0,1))
        self.assertFalse(conv["first"]["next_post"]["all_active"])
        self.assertTrue(conv["first"]["next_post"]["new_rows"])
        self.assertTrue(conv["first"]["B127"]["next_history_equal"])
        self.assertEqual(k["first"]["native"]["status"],"kv_writes_only")

    def test_detached_row_and_metadata(self):
        with self.assertRaises(ValueError):
            synthetic(alter=lambda doc:doc.update(pid=99))
        with self.assertRaises(ValueError):
            synthetic(alter=lambda doc:doc["groups"][1].reverse())
        with self.assertRaisesRegex(ValueError,"whole vs row"):
            t.compare(self.a,synthetic(alter=lambda doc:doc["rows"][32].reverse()))

    def test_sampler_does_not_infer_emission_from_sse_width(self):
        k=h("one")
        events=[dict(rank=0,step=i+1,rows=[[k,0 if i==0 else t.Q+i-1,t.Q if i==0 else 2,int(i!=0)]],
                     results=[[1,None if i==0 else False,t.tokens([i]),t.tokens([i]),
                               None if i==0 else t.tokens([999])]]) for i in range(512)]
        events[-1]["results"][0]=[2,True,t.tokens([511]),t.tokens([511,512]),t.tokens([511])]
        with patch.object(t.row,"_select",return_value=[]):
            run=t.sampler(events,{k:"request-00"},{k:[[i] for i in range(512)]})
            self.assertEqual(run["decisions"][-1][0],(512,True))
            events[1]["results"][0][1]=True
            with self.assertRaises(ValueError):
                t.sampler(events,{k:"request-00"},{k:[[i] for i in range(512)]})


if __name__=="__main__":
    unittest.main()
