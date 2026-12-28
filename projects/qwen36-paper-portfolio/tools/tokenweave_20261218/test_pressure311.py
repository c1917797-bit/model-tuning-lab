"""Exercise the initial two-ADD fixture against both actual admission implementations."""
import queue
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import cold305
import pressure311


def run(candidate,other=0):
    root=Path(__file__).resolve().parents[2]/"plugin/q38_weave/candidates/0.2.2rc2/src/q38_weave"
    source=(root/"intake.py").read_bytes().replace(b"\r\n",b"\n")
    code=cold305.derive(source) if candidate else source
    mod={}
    exec(compile(code,"intake.py","exec"),mod)
    class Engine:
        process_input_queue_block=True
        def __init__(self):
            self.input_queue=queue.Queue()
            self.aborts_queue=queue.Queue()
            self._weave_intake=mod["_Intake"]()
            self._weave_intake.block=896
            self.order=[]
            self.scheduler=SimpleNamespace(get_request_counts=lambda:(0,len(self.order)))
        def preprocess_add_request(self,req):
            return req,None
        def is_running(self):
            return True
        def has_work(self):
            return bool(self.order)
        def _notify_idle_state_callbacks(self):
            pass
        def _handle_client_request(self,kind,value):
            self.order.append(value[0].number)
        def _process_input_queue(self):
            while not self.input_queue.empty():
                self._handle_client_request(*self.input_queue.get_nowait())
        def _process_engine_step(self):
            return True
        def process_input_sockets(self,*args,**kwargs):
            raise AssertionError("no sockets")
    mod["_install"](Engine,"ADD")
    rec=[]
    pressure311.install(Engine,"ADD",rec.append)
    pressure311.install(Engine,"ADD",rec.append)
    e=Engine()
    def produce():
        for i in range(32):
            val=SimpleNamespace(prompt_token_ids=[10]*224+[i]*56,num_prompt_tokens=280,
                                client_index=other if i==1 else 0,number=i)
            e.input_queue.put(("ADD",e.preprocess_add_request(val)))
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(produce)
        e._process_input_queue()
        e._process_engine_step()
        future.result(timeout=3)
    e._process_input_queue()
    e._process_engine_step()
    return rec,e.order


class Pressure(unittest.TestCase):
    def test_control(self):
        (r,),ids=run(False)
        self.assertEqual((r["first"],r["left"],r["activated"]),(2,0,False))
        self.assertEqual(ids,list(range(32)))

    def test_cold(self):
        (r,),ids=run(True)
        self.assertEqual((r["first"],r["left"],r["activated"]),(1,1,True))
        self.assertEqual(ids,list(range(32)))

    def test_different_client(self):
        (r,),ids=run(True,1)
        self.assertEqual((r["first"],r["left"],r["activated"]),(2,0,False))
        self.assertEqual(ids,list(range(32)))


if __name__=="__main__":
    unittest.main()
