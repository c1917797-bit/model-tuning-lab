from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import batch170 as b
import queue170 as ctl
import handoff170 as h


class Batches(unittest.TestCase):
    def item(self,i):
        return (dict(task="MMLU",ordinal=i,prompt_tokens=2),
                dict(model="qwen38-27b",prompt=[i,3],max_tokens=2048,ignore_eos=False,
                     temperature=0,top_p=1,seed=0,n=1,stream=False,return_token_ids=True),{})

    def test_coverage(self):
        parts=b.ranges()
        self.assertEqual(len(parts),38)
        self.assertEqual([x for i,j in parts for x in range(i,j)],list(range(13,123)))
        ordinals=[]
        waves=0
        for i,j in parts:
            items=[self.item(n) for n in range(1483+(i-13)*128,min(15525,1483+(j-13)*128))]
            for key,rows,body in b.groups([None]*6+[items]):
                waves+=1
                ordinals.extend(x[0] for x in body["prompt"])
                self.assertEqual(len(body["prompt"]),len(rows))
                self.assertTrue(len(rows)==32 or (j==123 and len(rows)==26))
        self.assertEqual(ordinals,list(range(1483,15525)))
        self.assertEqual(waves,439)

    def fixture(self):
        body=b.body_for([self.item(11),self.item(12)])
        doc=dict(id="id",model=body["model"],choices=[dict(index=j,prompt_token_ids=[11+j,3],
              token_ids=[5],text="hello",finish_reason="stop") for j in range(2)],
              usage=dict(prompt_tokens=4,completion_tokens=2,total_tokens=6))
        return body,doc

    def test_binding(self):
        body,d=self.fixture()
        self.assertEqual(len(b.parse(body,d)),2)
        for key,value in (("index",1),("prompt_token_ids",[1]),("token_ids",[]),
                          ("finish_reason","length"),("finish_reason","abort")):
            item=dict(d["choices"][0],**{key:value})
            with self.assertRaises(ValueError):
                b.parse(body,dict(d,choices=[item,d["choices"][1]]))
        with self.assertRaises(ValueError):
            b.parse(body,dict(d,usage=dict(d["usage"],total_tokens=5)))
        x=self.item(3)
        x[1]["ignore_eos"]=True
        with self.assertRaises(ValueError):
            b.body_for([x])

    def test_redecode_in_frozen_shards(self):
        plan=dict(argv=["python"])
        rows=[({},[i],str(i),"stop") for i in range(384)]
        sizes=[]
        def decoder(*args,**kwargs):
            ids=json.loads(kwargs["input"])
            sizes.append(len(ids))
            self.assertTrue(1<=len(ids)<=128)
            return json.dumps([str(i[0]) for i in ids])
        with patch.object(b.sp,"check_output",side_effect=decoder):
            b.decode(plan,rows)
            self.assertEqual(sizes,[128]*3)
            b.decode(plan,rows[:90])
            self.assertEqual(sizes[-1],90)
            rows[-1]=({},[383],"incorrect","stop")
            with self.assertRaises(ValueError):
                b.decode(plan,rows)

    def test_transport(self):
        body,d=self.fixture()
        with TemporaryDirectory() as tmp,patch.object(b.http.client,"HTTPConnection") as conn:
            resp=conn.return_value.getresponse.return_value
            resp.status=200
            resp.read.return_value=json.dumps(d).encode()
            path=Path(tmp)/"x"
            with patch.object(b.time,"monotonic_ns",side_effect=[1000,2000]):
                expected=b.send(path,"http://127.0.0.1:8080/v1/completions",body,b.time.monotonic()+15,"test")
            self.assertEqual(b.read_http(path,body,"test")[0],expected)
            (path/"RESPONSE.json").write_text("{}")
            with self.assertRaises(ValueError):
                b.read_http(path,body,"test")

    def test_regression_despite_equal_scores(self):
        def arm(a):
            def row(i):
                ok=(a=="A")==bool(i)
                return dict(ordinal=i,length=1,correct=ok,missing=False,ids=str(ok),
                            text=str(ok),finish="stop",last=None)
            return dict(arm=a,profile=32,concurrency=32,proof=({} if a=="A" else
                        dict(pids=[1,2,3,4],mixed_events=0,direct_calls=0)),owner=a,
                        spec=dict(first_ordinal=0,count=2),packets=1,correct=1,tokens=2,
                        index=13,scored=[row(0),row(1)])
        a,z=arm("A"),arm("B")
        v=ctl.compare(a,z)
        self.assertEqual(v["frozen"]["lost"],[1])
        self.assertFalse(v["non_regression"])
        z["scored"].reverse()
        with self.assertRaises(ValueError):
            ctl.compare(a,z)

    def test_wrong_controller_rejected_before_handoff(self):
        with patch.object(h.q,"read",return_value=dict(h.ID,pid=11)), \
             patch.object(h.os,"pidfd_open",create=True) as op:
            with self.assertRaises(ValueError):
                h.drain(None)
            op.assert_not_called()

    def test_no_device_if_previous_failed(self):
        with patch.object(ctl.batch,"guard"),patch.object(ctl.r,"check"), \
             patch.object(ctl.r,"active",return_value=160000), \
             patch.object(h,"drain",side_effect=ValueError("incomplete")), \
             patch.object(ctl,"arm") as submit:
            with self.assertRaises(ValueError):
                ctl.schedule("test")
            submit.assert_not_called()
