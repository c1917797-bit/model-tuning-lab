from queue import Queue
from types import SimpleNamespace
import unittest
from idle211 import attach


class Intake(unittest.TestCase):
    def make(self):
        log=[]
        class Core:
            process_input_queue_block=True
            def __init__(self):
                self.input_queue=Queue()
                self.aborts_queue=Queue()
                self.received=[]
                self.scheduler=SimpleNamespace(get_request_counts=lambda:(1,len(self.received)-1),
                                               max_num_running_reqs=4)
            def has_work(self):
                return any(x[0]=="ADD" for x in self.received)
            def is_running(self):
                return True
            def _notify_idle_state_callbacks(self):
                pass
            def _handle_client_request(self,*item):
                self.received.append(item)
            def _process_input_queue(self):
                while not self.input_queue.empty():
                    self._handle_client_request(*self.input_queue.get_nowait())
        attach(Core,"ADD",log.append)
        attach(Core,"ADD",log.append)
        return Core(),log

    def test_fifo(self):
        core,log=self.make()
        items=[("ADD",i) for i in range(4)]
        for t in items:
            core.input_queue.put(t)
        core._process_input_queue()
        self.assertEqual(core.received,items[:1])
        core._process_input_queue()
        self.assertEqual(core.received,items)
        core._process_input_queue()
        self.assertEqual([x["reason"] for x in log],["skip"])

    def test_control_and_nonblocking(self):
        for first,block in [("WAKE",True),("ADD",False)]:
            core,log=self.make()
            core.process_input_queue_block=block
            items=[(first,0),("ADD",1)]
            for t in items:
                core.input_queue.put(t)
            core._process_input_queue()
            self.assertEqual(core.received,items)
            self.assertFalse(log)

    def test_second_poll_only(self):
        core,log=self.make()
        core.input_queue.put(("ADD",0))
        core._process_input_queue()
        core.input_queue.put(("ADD",1))
        core._process_input_queue()
        core._process_input_queue()
        self.assertEqual([x["reason"] for x in log],["collect"])
        self.assertEqual(log[0]["added"],0)
