from queue import Empty
from types import SimpleNamespace
import unittest
import burst196 as b


class Burst(unittest.TestCase):
    def core(self,counts,items,delta=0):
        log=[]
        class Core:
            def __init__(self):
                self.scheduler=SimpleNamespace(get_request_counts=lambda:counts,max_num_running_reqs=32)
                self.input_queue=self
                self.arrivals=[]
                self.times=[]
                self.now=0
            def is_running(self):
                return True
            def _process_input_queue(self):
                return "native"
            def _handle_client_request(self,k,v):
                self.arrivals.append((k,v))
            def get(self,timeout):
                self.times.append(timeout)
                self.now+=delta
                if not items:
                    raise Empty
                return items.pop(0)
        c=Core()
        b.attach(Core,'add',log.append,lambda:c.now)
        b.attach(Core,'add')
        return c,log

    def test_idle_full_decode_and_single(self):
        for state in ((0,6),(26,6),(6,0),(1,1)):
            c,log=self.core(state,[('add',1)])
            self.assertEqual(c._process_input_queue(),"native")
            self.assertFalse(c.times or c.arrivals)
            if state[1]:
                self.assertEqual(len(c._queued_events),1)

    def test_order_and_control(self):
        items=[("add",1),("add",2),("abort",1),("add",3)]
        c,log=self.core([1,4],list(items))
        c._process_input_queue()
        self.assertEqual(c.arrivals,items[:3])
        self.assertEqual(c._queued_events[0]["added"],2)

    def test_capacity(self):
        c,log=self.core([1,29],[('add',i) for i in range(10)])
        c._process_input_queue()
        self.assertEqual(len(c.arrivals),2)
        self.assertEqual(len(c._queued_events),1)

    def test_bounded_and_no_repeated_wait(self):
        counts=[1,4]
        c,log=self.core(counts,[('add',i) for i in range(16)],1_000_000)
        c._process_input_queue()
        self.assertEqual(len(c.times),8)
        self.assertLessEqual(max(c.times),0.002)
        c._process_input_queue()
        self.assertEqual(len(c._queued_events),1)
        counts[1]=0
        c._process_input_queue()
        counts[1]=4
        c._process_input_queue()
        counts[1]=0
        c._process_input_queue()
        self.assertEqual(len(log),2)

    def test_empty(self):
        c,log=self.core([2,5],[])
        c._process_input_queue()
        self.assertEqual(c._queued_events[0]["added"],0)
        self.assertEqual(len(c.times),1)

    def test_trace_distinguishes_skip(self):
        counts=[0,1]
        c,log=self.core(counts,[])
        c._process_input_queue()
        counts[:]=[1,31]
        c._process_input_queue()
        self.assertFalse(log)
        counts[:]=[32,0]
        c._process_input_queue()
        self.assertEqual([x["reason"] for x in log],["initial","full"])
        self.assertFalse(c.times)
