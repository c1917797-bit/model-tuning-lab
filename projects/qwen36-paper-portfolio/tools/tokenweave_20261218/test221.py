"""FIFO observer and diagnostic receipt tests; no device imports."""
from queue import Queue
from unittest import TestCase
from arrival221 import summarize
from probe221 import attach, Intake


class QueueTest(TestCase):
    def test_fifo(self):
        rows = []

        class Fake:
            def _process_input_queue(self):
                while not self.input_queue.empty():
                    self.output.append(self.input_queue.get_nowait())
                return 43

            def run_busy_loop(self):
                for batch in [[("ADD", 5)], [("ABORT", 5), ("ADD", 6), ("ADD", 7)]]:
                    for event in batch:
                        self.input_queue.put_nowait(event)
                    self.marker = self._process_input_queue()
                for _ in range(7):
                    self._process_input_queue()
                return 19

        attach(Fake, "ADD", rows.extend)
        attach(Fake, "ADD", rows.extend)
        engine = Fake()
        engine.input_queue = Queue()
        engine.output = []
        self.assertEqual(engine.run_busy_loop(),19)
        self.assertEqual(engine.marker,43)
        self.assertEqual(engine.output,[("ADD",5),("ABORT",5),("ADD",6),("ADD",7)])
        self.assertEqual(sum(len(x["arrivals"]) for x in rows),3)
        self.assertTrue(engine.input_queue.empty())
        q = Queue()
        q.put(("ADD",0))
        with self.assertRaises(RuntimeError):
            Intake(q, "ADD", rows.extend)

    def test_cut(self):
        rows = [dict(pid=3,step=12,begin=1,end=6,arrivals=[[2,3]]),
                dict(pid=3,step=13,begin=9,end=12,arrivals=[[7,10]]),
                dict(pid=3,step=14,begin=14,end=20,arrivals=[[11,15],[13,16]])]
        frames = [dict(first=77,prefill=[(1,370,0,0),(1,345,1,2)])]
        result = summarize(rows,[4],frames)
        x = result["packets"][0]
        self.assertEqual([x["first_intake"],x["cumulative_second"],x["visible_by_return"],x["late"]],[1,2,3,1])
        self.assertEqual((x["drain_to_poll_ns"],x["max_interarrival_ns"]),(3,5))
        with self.assertRaises(ValueError):
            summarize(rows,[8],frames)
        with self.assertRaises(ValueError):
            summarize(rows[:-1]+[dict(rows[-1],pid=5)],[4],frames)
        with self.assertRaises(ValueError):
            summarize(rows[:-1]+[dict(rows[-1],arrivals=[[19,18],[19,20]])],[4],frames)

    def test_queue_states(self):
        from read221 import classify
        x = dict(first_intake=1, cumulative_second=11, visible_by_return=11, size=32, late=21)
        self.assertEqual(classify(x), "late_arrivals")
        self.assertEqual(classify(dict(x,visible_by_return=32,late=0)), "edge_overlap")
        self.assertEqual(classify(dict(x,cumulative_second=32,visible_by_return=32,late=0)), "all_taken")
        with self.assertRaises(ValueError):
            classify(dict(x,late=0))
