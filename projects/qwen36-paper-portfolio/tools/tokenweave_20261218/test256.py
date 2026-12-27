import queue
from types import SimpleNamespace
import unittest

from fifo256 import attach, cut, online


class Policy(unittest.TestCase):
    def test_pivot_and_abstention(self):
        self.assertIn(cut([270]*31), (15, 16))
        for values in ([310]*31, [100]*31, [270]*30, [270]*30+[896], [65536]*31, [], [270]*30+[0]):
            self.assertIsNone(cut(values))

    def test_budget(self):
        for size in range(1,896):
            counts = [size]*31
            n = cut(counts)
            if n is not None:
                self.assertLessEqual(n*size+2,8064)
                self.assertLessEqual((31-n)*size+2*(n+1),8064)
                self.assertGreater(31*size+2,8064)

    def test_controls_fifo_and_native(self):
        class Core:
            process_input_queue_block=True
            def __init__(self):
                self.input_queue=queue.Queue()
                self.aborts_queue=queue.Queue()
                self.scheduler=SimpleNamespace(max_num_running_reqs=32, get_request_counts=lambda:(1,0))
                self.order=[]
            def _notify_idle_state_callbacks(self):
                pass
            def has_work(self):
                return bool(self.order)
            def is_running(self):
                return True
            def _handle_client_request(self, op, payload):
                self.order.append(payload[1])
            def _process_input_queue(self):
                while not self.input_queue.empty():
                    self._handle_client_request(*self.input_queue.get_nowait())

        events=[]
        attach(Core, "add", events.append)
        attach(Core, "add", events.append)
        for size, control in [(270,False),(65536,False),(270,True)]:
            obj=Core()
            events.clear()
            for i in range(32):
                obj.input_queue.put(("stop" if control and i==14 else "add",
                                    (SimpleNamespace(num_prompt_tokens=size),i)))
            obj._process_input_queue()
            if size>896:
                self.assertEqual(len(obj.order),32)
            else:
                self.assertEqual(obj.order,[0])
                obj._process_input_queue()
                self.assertEqual(len(obj.order),32 if control else 1+cut([270]*31))
                obj._process_input_queue()
            self.assertEqual(obj.order,list(range(32)))

    def test_partial(self):
        for size in (1,10,14):
            self.assertIsNone(online([270]*size))
        for size in (15,18,22,28,30):
            self.assertEqual(online([270]*size), 14)
            self.assertIsNone(online([310]*size))
            self.assertIsNone(online([5000]*size))
        self.assertEqual(online([270]*31),cut([270]*31))
        for i in range(1,32):
            for size in range(180,420):
                v=online([size]*i)
                if v is not None:
                    self.assertTrue(0<v<i)
                    self.assertLessEqual(v*size+2,8064)
