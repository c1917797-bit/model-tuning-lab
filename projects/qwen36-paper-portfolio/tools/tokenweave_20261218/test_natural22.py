import asyncio
import unittest
from unittest.mock import patch
import natural22 as n


class NaturalTest(unittest.TestCase):
    def setUp(self):
        self.keys=[f"{i:064x}" for i in range(34)]
        self.order=self.keys[:2]+self.keys[:1:-1]

    def test_extract(self):
        layout=[[(k,0,1,0),(k,1,7,0)] for k in self.order]
        self.assertEqual(n.sequence(layout,self.keys),self.order)
        with self.assertRaises(Exception):
            n.sequence(layout[1:],self.keys)
        with self.assertRaises(Exception):
            n.sequence(layout[::-1],self.keys)

    def test_sort(self):
        scope={}
        exec(n.render(self.order),scope)
        async def wave():
            w=scope["Window"](32)
            return await asyncio.gather(*(w.enter(k) for k in self.keys[2:]))
        self.assertEqual([x["order"] for x in asyncio.run(wave())],list(range(31,-1,-1)))

    def test_proof(self):
        keys=self.order
        records=[dict(key=k) for k in keys]
        def check(api,core,cases,length):
            self.assertEqual([x["key"] for x in api],list(range(34)))
            self.assertEqual(list(cases.values()),keys)
            return list(range(33,1,-1)),list(range(2,34)),dict(complete_single_wave=True)
        validate=n.validation(keys)
        with patch.object(n.ordered,"validate",check):
            a,d,_=validate(records,[],dict(zip(keys,keys)),65536)
            self.assertEqual(d,keys[2:])
            self.assertEqual(a,self.keys[2:])
        with patch.object(n.ordered,"validate",return_value=([],[],dict(complete_single_wave=True))):
            with self.assertRaises(Exception):
                validate(records,[],{},65536)

    def test_full_match(self):
        m=dict(http=dict(warm_exact=2,measured_exact=32),same_layout=True,
               warm_matches=dict(slot=1024),measured_matches=dict(slot=16384))
        d=dict(alignment=m,initial=dict(counts=dict(same_hidden=32,same_logits=32)),uncovered_rows=[])
        self.assertTrue(all(n.gates(d).values()))
        m["measured_matches"]["slot"]-=1
        self.assertFalse(n.gates(d)["events"])
        d["uncovered_rows"]=[9000]
        self.assertFalse(n.gates(d)["coverage"])

    def test_events(self):
        e=n.free.obs.Event(5,2,1,6,9,True,"prefill",None,None,0,10)
        a=dict(layout=[1],events=[[e]*512]*34)
        b=dict(layout=[1],events=[[e]*512 for _ in range(34)])
        b["events"][-1][-1]=e._replace(offset=9)
        with patch.object(n.free.obs,"comparison",return_value={}):
            c=n.align(a,b)
        self.assertEqual(c["warm_matches"]["offset"],1024)
        self.assertEqual(c["measured_matches"]["offset"],16383)
        self.assertEqual(c["measured_matches"]["step"],16384)


if __name__=="__main__":
    unittest.main()
