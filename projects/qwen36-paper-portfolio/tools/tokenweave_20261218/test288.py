import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import direct288 as d
import hops287
import probe287 as p
import test_probe287 as fixture


class TestSingle(unittest.TestCase):
    def test_exactly_once(self):
        cls = fixture.engine()
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(fixture.zmq, DEALER=5, TYPE=16, RCVTIMEO=27,
                                                                 create=True):
            base = Path(tmp)
            d.attach(cls, base, p)
            fn = cls.process_input_sockets
            d.attach(cls, base, p)
            self.assertIs(fn, cls.process_input_sockets)
            payload = [("add", fixture.EngineCoreRequest("one")), ("abort", b"stop"),
                       ("add", fixture.EngineCoreRequest("two"))]
            reference = fixture.Socket(payload.copy(), [])
            observed = fixture.Socket(payload.copy(), [])
            observed.getsockopt = {16:5,27:-1}.__getitem__
            expected = fixture.engine()().process_input_sockets([reference],None,b"id",None)
            actual = cls().process_input_sockets([observed],None,b"id",None)
            self.assertEqual(expected, actual)
            self.assertEqual(observed.log, [e for e in reference.log if e[0] != "poll"])
            self.assertEqual(observed.log.count(("recv", False)), 3)
            rows = hops287.decode((base/"socket.bin").read_bytes())
            self.assertEqual(len(rows), 2)
            who = json.loads((base/"direct.json").read_bytes())
            self.assertEqual((who["pid"], who["tid"]), rows[0][1:3])
            self.assertIs(fixture.zmq.Poller, fixture.Poller)

    def test_scope_and_timeout(self):
        cls = fixture.engine()
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(fixture.zmq, DEALER=5, TYPE=16, RCVTIMEO=27,
                                                                 create=True):
            base = Path(tmp)
            d.attach(cls, base, p)
            observed = fixture.Socket([("abort", b"stop")], [])
            cls().process_input_sockets([observed], "coord", b"id", None)
            self.assertIn(("poll", 1), observed.log)
            observed.getsockopt = {16:5,27:100}.__getitem__
            with self.assertRaises(RuntimeError):
                cls().process_input_sockets([observed], None, b"id", None)
            self.assertFalse(list(base.iterdir()))
            pending = d.Pending([7])
            self.assertEqual(pending.recv_multipart(copy=False), [7])
            with self.assertRaises(RuntimeError):
                pending.recv_multipart(copy=False)


if __name__ == "__main__":
    unittest.main()
