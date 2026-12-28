"""Exercise the actual rc4 intake source with a fake single-core client and DEALER."""
import asyncio
from hashlib import sha256
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import probe333 as p
from test_intake297 import Socket, fixture, zmq


RC4 = (Path(__file__).resolve().parents[2] /
       "plugin/q38_weave/candidates/0.2.2rc4/src/q38_weave/intake.py")


def intake():
    data = RC4.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != p.INTAKE:
        raise AssertionError("rc4 source changed")
    module = ModuleType("q38_weave.intake")
    exec(compile(data, str(RC4), "exec"), vars(module))
    return module


def client():
    class Client:
        def _send_input(self, request_type, request):
            if request_type == "other":
                return request
            future = asyncio.get_running_loop().create_future()
            if request.pending:
                asyncio.get_running_loop().call_soon(future.set_result, request)
            else:
                future.set_result(request)
            request.future = future
            return future

        async def add_request_async(self, request):
            original = self._send_input("add", request)
            if original is not request.future:
                raise AssertionError("changed future")
            return await original
    return Client


class Observer(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.root = Path(temp.name)
        self.addCleanup(temp.cleanup)
        real = p.Records

        def track(*args):
            record = real(*args)
            self.addCleanup(record.buf.close)
            return record
        patcher = patch.object(p, "Records", track)
        patcher.start()
        self.addCleanup(patcher.stop)

    def rows(self, kind, n):
        data = (self.root / ("q333_" + kind + ".bin")).read_bytes()
        self.assertNotIn(b"secret", data)
        self.assertEqual(len(data), p.LIMIT*p.ROW.size)
        self.assertFalse(any(data[n*p.ROW.size:]))
        values = list(p.ROW.iter_unpack(data[:n*p.ROW.size]))
        self.assertTrue(all(pid and tid for _,pid,tid,*_ in values))
        return [(key, vals) for key,pid,tid,*vals in values]

    def test_api_original_await(self):
        cls = client()
        p.observe_client(cls, "add", self.root)
        obj = cls()
        self.assertIs(obj._send_input("other", obj), obj)
        self.assertFalse(list(self.root.iterdir()))
        a,b = [SimpleNamespace(request_id="secret"+str(i),pending=flag)
               for i,flag in enumerate([True,False])]

        async def run():
            return await asyncio.gather(obj.add_request_async(a), obj.add_request_async(b))

        result = asyncio.run(run())
        self.assertIs(result[0], a)
        self.assertIs(result[1], b)
        actual = dict(self.rows("api",2))
        for req in (a,b):
            begin,start,end,done,finish,z = actual[p.tag(req)]
            self.assertTrue(0 < begin <= start <= end <= finish)
            self.assertEqual((done,z), (int(not req.pending),0))

    def test_original_poller_empty_native_and_hit(self):
        module = intake()
        cls = fixture()
        cls.run_busy_loop = lambda engine: engine
        cls.preprocess_add_request = lambda engine,request: (request,0)
        module._install(cls,"add")
        c = client()
        orig, factory, zmq_poll = cls.process_input_sockets, module._private_zmq, zmq.Poller
        p.attach(c,cls,"add",self.root)
        instrumented = cls.process_input_sockets
        self.assertTrue(instrumented._weave_receiver)
        self.assertIsNot(orig,instrumented)
        self.assertIs(module._private_zmq,factory)
        p.attach(c,cls,"add",self.root)
        self.assertIs(instrumented,cls.process_input_sockets)
        obj = cls()
        sock = Socket()
        obj.run_busy_loop()
        # The fake receiver returns immediately. Retain the state it registered
        # so the test can drive its poller as if still inside the native loop.
        state = obj.process_input_sockets([sock],None,b"id",lambda e: e._weave_intake)
        obj._weave_intake = state
        self.assertIs(zmq.Poller,zmq_poll)
        requests = [SimpleNamespace(request_id="secret-"+str(i),num_prompt_tokens=3,
                                    prompt_token_ids=[10,20,30]) for i in range(3)]
        sock.frames = ["control",requests[0],requests[1],None,requests[2]]

        def read():
            ((handle,_),) = obj.poller.poll()
            value = handle.recv_multipart(copy=False)
            if value == "control":
                obj.input_queue.put(("utility",0))
            else:
                obj.input_queue.put(("add",obj.preprocess_add_request(value)))

        read()
        read()
        self.assertEqual(obj.run(),"finished")
        state.active = True
        read()
        read()
        state.active = False
        self.assertEqual(obj.run(),"finished")
        self.assertEqual(obj.run(),"finished")
        self.assertEqual([x[1][0] for x in obj.order if x[0]=="add"],requests)
        self.assertEqual(sock.log,["poll",(False,0),"poll",(False,0),
                                   (False,1),(False,1),"poll",(False,0)])
        self.assertFalse(sock.frames)
        rv,pp,steps = self.rows("recv",3),self.rows("pop",3),self.rows("step",2)
        keys = [p.tag(r) for r in requests]
        self.assertEqual([key for key,v in rv],keys)
        self.assertEqual([key for key,v in pp],keys)
        self.assertEqual([key for key,v in steps],keys[:2])
        self.assertEqual([v[-1] for key,v in rv],[0,1,2])
        self.assertEqual([v[1] for key,v in pp],[1,2,2])
        self.assertEqual([v[-1] for key,v in steps],[1,2])
        for (_,v),(_,times) in zip(rv,pp):
            self.assertEqual(sorted(v[:5]),v[:5])
            self.assertLessEqual(v[4],times[0])
            serial,start,end,enter,exit,_ = steps[times[1]-1][1]
            self.assertTrue(start<=times[0]<=end<=enter<=exit)

    def test_no_rc4_no_attachment(self):
        cls = fixture()
        cls.run_busy_loop = lambda self: None
        with self.assertRaises(RuntimeError):
            p.attach(client(),cls,"add",self.root)
        self.assertFalse(list(self.root.iterdir()))

    def test_registration_inert(self):
        with patch.dict(p.os.environ,VLLM_PLUGINS="q38_weave"):
            p.register()
        with patch.dict(p.os.environ,VLLM_PLUGINS="q333_probe"):
            with self.assertRaises(RuntimeError):
                p.register()


if __name__=="__main__":
    unittest.main()
