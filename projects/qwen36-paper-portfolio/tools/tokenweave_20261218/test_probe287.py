"""Exercise the receiver with ordinary Python fakes and the S226 lineage."""
from hashlib import sha256
import os
from pathlib import Path
import tempfile
from threading import get_native_id
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import probe226
import probe287 as p


class EngineCoreRequest:
    def __init__(self, rid):
        self.request_id = rid


class MsgpackDecoder:
    def __init__(self, kind=None, *, oob_tensor_provider):
        self.kind = kind
        self.log = oob_tensor_provider

    def decode(self, frames):
        self.log.append(("decode", self.kind, *frames))
        return frames[0]


class Socket:
    def __init__(self, payloads, log):
        self.payloads, self.log = payloads, log

    def recv_multipart(self, *, copy):
        self.log.append(("recv", copy))
        return self.payloads.pop(0)


class Poller:
    def register(self, socket, mask):
        self.socket, self.mask = socket, mask

    def poll(self):
        self.socket.log.append(("poll", self.mask))
        return [(self.socket, self.mask)]


zmq = SimpleNamespace(Poller=Poller, POLLIN=1)


def engine():
    class Core:
        def process_input_sockets(self, input_addresses, coord_input_address, identity, ready_event):
            sock = input_addresses[0]
            add = MsgpackDecoder(EngineCoreRequest, oob_tensor_provider=sock.log)
            generic = MsgpackDecoder(oob_tensor_provider=sock.log)
            poller = zmq.Poller()
            poller.register(sock, zmq.POLLIN)
            result = []
            while sock.payloads:
                for src, _ in poller.poll():
                    kind, *frames = src.recv_multipart(copy=False)
                    if kind == "add":
                        result.append(self.preprocess_add_request(add.decode(frames)))
                    else:
                        result.append(generic.decode(frames))
            return result

        def preprocess_add_request(self, req):
            return req

    return Core


class SocketProbe(unittest.TestCase):
    def test_native_calls_s226_alignment_and_privacy(self):
        class Client:
            _send_input = _send_input_message = None

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cls = engine()
            probe226.attach(Client, cls, "add", root)
            native = cls.process_input_sockets
            p.attach(cls, root)
            installed = cls.process_input_sockets
            p.attach(cls, root)
            self.assertIs(cls.process_input_sockets, installed)
            one, two = (EngineCoreRequest("do-not-log-this-" + x) for x in "ab")
            opaque = b"private-control"
            body = b"private-body"
            rows = [("add", one, body), ("abort", opaque), ("add", two, body)]
            reference = Socket(rows.copy(), [])
            observed = Socket(rows.copy(), [])
            expected = engine()().process_input_sockets([reference], None, b"id", None)
            actual = cls().process_input_sockets([observed], None, b"id", None)
            self.assertEqual(expected, actual)
            self.assertEqual(observed.log, reference.log)
            self.assertEqual(observed.log.count(("recv", False)), 3)
            self.assertEqual(observed.log.count(("poll", 1)), 3)
            self.assertIs(native.__globals__["MsgpackDecoder"], MsgpackDecoder)
            self.assertIs(native.__globals__["zmq"].Poller, Poller)
            for cell in cls.preprocess_add_request.__closure__:
                if isinstance(cell.cell_contents, probe226.Recorder):
                    cell.cell_contents.buf.close()
            raw = (root / "socket.bin").read_bytes()
            self.assertEqual(len(raw), 120 * 512)
            self.assertFalse(any(raw[2*p.ROW.size:]))
            for secret in (opaque, body, b"do-not-log-this"):
                self.assertNotIn(secret, raw)
            decoded = (root / "decoded.bin").read_bytes()
            last_wall = last_cpu = 0
            for i, req in enumerate((one, two)):
                row = p.ROW.unpack_from(raw, i*p.ROW.size)
                other = probe226.ROW.unpack_from(decoded, i*probe226.ROW.size)
                self.assertEqual(row[:3], other[:3])
                self.assertEqual(row[:3], (sha256(req.request_id.encode()).digest()[:16],
                                            os.getpid(), get_native_id()))
                for n in (3, 7, 11):
                    wall0, wall1, cpu0, cpu1 = row[n:n+4]
                    self.assertTrue(last_wall <= wall0 <= wall1)
                    self.assertTrue(last_cpu <= cpu0 <= cpu1)
                    last_wall, last_cpu = wall1, cpu1
                self.assertLessEqual(last_wall, other[3])
                self.assertLessEqual(last_cpu, other[6])

    def test_out_of_scope_and_control_have_no_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cls = engine()
            p.attach(cls, root)
            req = EngineCoreRequest("skip")
            for coord, extra in (("other", []), (None, [object()])):
                src = Socket([("add", req)], [])
                self.assertEqual(cls().process_input_sockets([src, *extra], coord, b"i", None), [req])
            ctl = Socket([("utility", 1)], [])
            self.assertEqual(cls().process_input_sockets([ctl], None, b"i", None), [1])
            self.assertEqual(list(root.iterdir()), [])

    def test_never_overwrite_and_guard_missing_companion(self):
        with patch.dict(os.environ, VLLM_PLUGINS="base"):
            p.register()
        with patch.dict(os.environ, VLLM_PLUGINS="q287_probe"):
            with self.assertRaisesRegex(RuntimeError, "q226_probe"):
                p.register()
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "socket.bin"
            file.write_bytes(b"sealed")
            cls = engine()
            p.attach(cls, file.parent)
            with self.assertRaises(FileExistsError):
                cls().process_input_sockets([Socket([("add", EngineCoreRequest("id"))], [])],
                                            None, b"i", None)
            self.assertEqual(file.read_bytes(), b"sealed")


if __name__ == "__main__":
    unittest.main()
