import unittest


class Compare(unittest.TestCase):
    def test_wave_control(self):
        from wave174 import classify
        def row(ids):
            return (dict(first=1,size=4,prefill=[(1,111,0,0)],mixed_direct_calls=0,
                         projection_eligible=[],steps=1),[[v] for v in ids],[(1,111,0,0)],"hash")
        x=classify(row([1,1,1,1]),row([1,2,2,2]),row([1,1,2,3]))
        self.assertEqual(x["matches"],dict(both=1,native_only=1,old_only=1,neither=1))
        drift=(*row([1,1,2,3])[:3],"other")
        with self.assertRaises(ValueError):
            classify(row([1,1,1,1]),row([1,2,2,2]),drift)

    def test_serial_first_difference_is_not_a_vote(self):
        from control174 import classify
        for seq,choice in (([1,2],"native"),([1,3],"candidate"),([2,2],"different_prefix"),
                           ([1],"ended"),([1,4],"neither")):
            item=classify([1,2,4],[1,3,5],seq)
            self.assertEqual(item,dict(pos=2,same_as_c1=[False,False],choice=choice))

    def test_sse_order_is_only_an_observation(self):
        import order174 as order
        keys=order.fc.KEYS
        rows={k:dict(first=i,request=str(i),ids=[1,2]) for i,k in enumerate(keys)}
        frame=dict(rows=rows,order=keys[2:],start={k:i for i,k in enumerate(keys[2:])},
                   frames=[[1,4,0,0],[1,2,1,1]])
        other=dict(frame,rows=rows.copy())
        other["rows"][keys[-1]]=dict(rows[keys[-1]],ids=[1,3])
        comp=order.compare(frame,other)
        self.assertEqual((comp["matched"],comp["same_http_rank"],comp["first_geometry_delta"]),(31,32,None))
        self.assertEqual(comp["different"][0]["position"],2)
        other["rows"][keys[-1]]["request"]="unmatched"
        with self.assertRaises(ValueError):
            order.compare(frame,other)

    def test_denial_must_match_owner(self):
        from pathlib import Path
        import tempfile
        import json
        from retry174 import denied
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            d=root/"tp4-sample.ticket"
            d.mkdir()
            r=d/"admission_denied.json"
            r.write_text(json.dumps(dict(status=75,reason="another TP4 reservation has priority")))
            self.assertTrue(denied(r,root,"sample"))
            with self.assertRaises(ValueError):
                denied(r,root,"different")
            r.write_text(json.dumps(dict(status=75,reason="unknown")))
            self.assertFalse(denied(r,root,"sample"))
