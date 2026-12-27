import tempfile
from pathlib import Path
import unittest
from probe226 import attach, ROW
from hops226 import decode,summarize


class Hops(unittest.TestCase):
    def test_call_contract(self):
        class Client:
            def _send_input(self,t,r,engine=None):
                return self._send_input_message((t,r),engine)
            def _send_input_message(self,msg,engine):
                return result
        class Core:
            def preprocess_add_request(self,request):
                return request,0
        result=object()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            attach(Client,Core,"add",root)
            call=Client._send_input
            attach(Client,Core,"add",root)
            self.assertIs(call,Client._send_input)
            client=Client()
            self.assertIs(client._send_input("other",None),result)
            self.assertFalse(list(root.iterdir()))
            req=type("Req",(),{"request_id":"request-88"})()
            self.assertIs(client._send_input("add",req,engine=b"x"),result)
            self.assertEqual(Core().preprocess_add_request(req),(req,0))
            api,core=[(root/name).read_bytes() for name in ("submit.bin","decoded.bin")]
            self.assertNotIn(b"request-88",api)
            self.assertEqual(decode(api)[0][0],decode(core)[0][0])
            for bad in [api[:-1],api[:-1]+b"x",api[:ROW.size]+api[:-ROW.size]]:
                with self.assertRaises(ValueError):
                    decode(bad)
            for func in (call,Core.preprocess_add_request):
                for cell in func.__closure__:
                    if hasattr(cell.cell_contents,"buf"):
                        cell.cell_contents.buf.close()

    def test_frontiers(self):
        def stamp(i,p,t):
            return (i,p,p,t,t,t+1,t,t+1)
        api=[stamp(i,1,t) for i,t in enumerate((5,21,49,60,90))]
        core=[stamp(i,2,t) for i,t in enumerate((7,25,55,64,100))]
        trace=[dict(step=i,end=end,pid=2,arrivals=arr) for i,end,arr in
               [(1,15,[(9,12)]),(2,40,[(27,33)]),(3,81,[(57,75),(66,77)])]]
        f=summarize(api,core,trace,[4])[0]
        self.assertEqual([f[k] for k in ("taken","ready","decoded","submitted")],[2]*4)
        for t,expected in [(26,(2,0,1)),(43,(1,1,0)),(56,(0,1,1))]:
            a=api[:]
            if t==26:
                a[1]=stamp(1,1,20)
                a[2]=stamp(2,1,24)
                a[3]=stamp(3,1,25)
                c=core[:]
                c[1]=stamp(1,2,25)
                trace[1].update(end=t,arrivals=[])
                trace[2]["arrivals"]=[(27,30),(57,75),(66,77)]
            else:
                a[2]=stamp(2,1,34)
                c=core
                trace[1].update(end=t,arrivals=[(27,33)])
                trace[2]["arrivals"]=[(57,75),(66,77)]
            f=summarize(a,c,trace,[4])[0]
            self.assertEqual((f["in_transit"],f["api_remaining"],f["after_decode"]),expected)
        for malformed in [core[:2],core[1:]+core[:1]]:
            with self.assertRaises(ValueError):
                summarize(api,malformed,trace,[4])
