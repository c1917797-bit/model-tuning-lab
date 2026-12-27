from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import direct288 as d
import probe287 as p
import tail289 as t
from test_probe287 import Poller


class TestPhase(unittest.TestCase):
    def test_idle_active_and_exception(self):
        class Engine:
            scheduler = SimpleNamespace(get_request_counts=lambda:(0, 3))
            def _process_engine_step(self):
                if not getattr(self, "_active289", False):
                    return "native"
                raise ValueError("exit")
        t.phase(Engine)
        engine = Engine()
        with self.assertRaises(ValueError):
            engine._process_engine_step()
        self.assertFalse(engine._active289)
        engine.scheduler.get_request_counts = lambda:(2, 1)
        self.assertEqual(engine._process_engine_step(), "native")

    def test_control_and_fallback(self):
        class Again(Exception):
            pass
        class Socket:
            def __init__(self):
                self.log = []
                self.items = [["first"], ["second"], None, ["control"]]
            def getsockopt(self, key):
                return {16:5,27:-1}[key]
            def recv_multipart(self, *, copy, flags=0):
                self.log.append(("recv", copy, flags))
                item = self.items.pop(0)
                if item is None:
                    raise Again()
                return item
        module = SimpleNamespace(Poller=Poller, POLLIN=1, TYPE=16, DEALER=5, RCVTIMEO=27,
                                 DONTWAIT=1, Again=Again)
        engine, sock = SimpleNamespace(), Socket()
        stats = bytearray(t.ROW.size)
        with tempfile.TemporaryDirectory() as tmp:
            poll = t.private(module, Path(tmp), engine, d, p, stats).Poller()
            poll.register(sock,1)
            def get():
                return poll.poll()[0][0].recv_multipart(copy=False)
            self.assertEqual(get(), ["first"])
            engine._active289 = True
            self.assertEqual(get(), ["second"])
            self.assertEqual(get(), ["control"])
            self.assertEqual(t.ROW.unpack(stats), (1,1,2))
            self.assertFalse(sock.items)
            self.assertEqual(sock.log, [("poll",1),("recv",False,0),("recv",False,1),
                                        ("recv",False,1),("poll",1),("recv",False,0)])


if __name__ == "__main__":
    unittest.main()
