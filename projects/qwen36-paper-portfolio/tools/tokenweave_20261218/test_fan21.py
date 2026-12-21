"""Local loopback contracts only. These tests do not import a model or use a device."""
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import urllib.request

import fan21 as fan


def opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request_case(base,key,alias,body,out,deadline,barrier=None):
    folder=out/key
    folder.mkdir()
    (folder/"request.json").write_bytes(body)
    req=urllib.request.Request(base+"/v1/completions",data=body,headers={"Content-Type":"application/json"})
    client=opener()
    if barrier is not None:
        barrier.wait(timeout=10)
    submit=time.monotonic_ns()
    with client.open(req,timeout=10) as r:
        content=r.read()
        first=time.monotonic_ns()
    return dict(ok=content==b"data: [DONE]\n\n",request=fan.fc.sha(body),
                submit=submit,first=first,end=time.monotonic_ns())


class Metrics:
    def __init__(self,*args):
        self.events=[]
    def __enter__(self):
        return self
    def __exit__(self,*args):
        if self.events!=["before","start","finish","after"]:
            raise AssertionError("metrics lifecycle")
    def start(self):
        self.events.append("start")
    def finish(self):
        self.events.append("finish")
    def sample(self,event):
        self.events.append(event)


class Loopback(ThreadingHTTPServer):
    request_queue_size=64


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body=self.rfile.read(int(self.headers["Content-Length"]))
        with self.server.lock:
            self.server.received.append((self.client_address[1],fan.fc.sha(body)))
            measurement=len(self.server.received)>2
        if measurement:
            # No response until every measured request has reached the server.
            # Serial or throttled requests must not pass the test.
            self.server.all_received.wait(10)
            # A local response can precede another sender reacquiring the GIL
            # after sendall. Only the server waits. GetTickCount64 can put
            # receipts and the reply in one 15.625 ms tick on Windows.
            if not self.server.writes_recorded.wait(10):
                raise TimeoutError("incomplete sender receipts")
            tick = time.monotonic_ns()
            while time.monotonic_ns() == tick:
                time.sleep(0.001)
        data=b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self,*args):
        pass


class Preconnected(unittest.TestCase):
    def setUp(self):
        self.wire=NS(opener=opener,request_case=request_case,Metrics=Metrics,
                     Deadline=lambda *_:NS(remaining=lambda:15))
        self.h=NS(ALIAS="local",KEYS=fan.fc.KEYS,write=lambda p,d:p.write_text(json.dumps(d)))
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out=Path(self.tmp.name)/"client"

    def test_all_32_native_openers_send_one_frozen_body_after_release(self):
        rows=[json.dumps(dict(k=k,payload="x"*65536)).encode() for k in fan.fc.KEYS]
        pins={k:fan.fc.sha(row) for k,row in zip(fan.fc.KEYS,rows)}
        server=Loopback(("127.0.0.1",0),Handler)
        port=server.server_port
        server.received=[]
        server.lock=threading.Lock()
        server.all_received=threading.Barrier(32)
        server.writes_recorded=threading.Event()
        server.posted=set()
        class Recorded(fan.Once):
            def send(self,data):
                super().send(data)
                if data.startswith(b"{"):
                    with server.lock:
                        server.posted.add(self.sock.getsockname())
                        if len(server.posted)==32:
                            server.writes_recorded.set()
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            with patch.object(fan,"Once",Recorded):
                fan.collect(self.wire,self.h,pins,f"http://127.0.0.1:{port}",rows,self.out,15)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(5)
        self.assertIs(request_case.__globals__["opener"],opener)
        doc=fan.read(self.out/"CLIENT_RESULT.json")
        trace=fan.read(self.out/"FAN21.json")
        emitted=doc["measured"]
        self.assertIsNone(doc["error"])
        self.assertEqual(len(server.received),34)
        self.assertEqual({(c["client_port"],c["sent_body_sha256"]) for c in trace["connections"]},
                         set(server.received[2:]))
        self.assertEqual(fan.check_network(trace,doc["release_ns"],emitted,port)["preconnected"],32)
        for key,bad in {"client_port":trace["connections"][1]["client_port"],
                        "server_port":port+1,"first_write_ns":doc["release_ns"]-1,
                        "wake_ns":doc["release_ns"]-1,"connected_ns":doc["release_ns"]+1,
                        "sent_body_sha256":"drift"}.items():
            changed=deepcopy(trace)
            changed["connections"][0][key]=bad
            with self.assertRaises(ValueError):
                fan.check_network(changed,doc["release_ns"],emitted,port)

    def test_body_drift_before_connect_and_no_reuse(self):
        folder=Path(self.tmp.name)
        (folder/"request.json").write_bytes(b"bad")
        gate=fan.Gate(self.wire,"http://127.0.0.1:1234","request-00",folder,
                      fan.fc.sha(b"expected"),threading.Barrier(1),None)
        gate.opener()
        with self.assertRaisesRegex(ValueError,"encoded request changed"):
            gate.wait()
        with self.assertRaisesRegex(ValueError,"second opener"):
            gate.opener()
        with self.assertRaisesRegex(ValueError,"unreleased"):
            gate.take(gate.host)
        self.assertIsNone(gate.conn)
        conn=fan.Once(gate.host,1)
        conn.connected=True
        with self.assertRaisesRegex(ValueError,"second connection"):
            conn.connect()

    def test_pair_keeps_early_and_late_differences(self):
        def doc(n):
            return dict(info=dict(owner=str(n),trace_sha256=str(n),sse_set_sha256=str(n)),
                        ident="pinned",release=n,pid=n,steps=[(1,7168,1,2)],
                        rows=[dict(ids=[1]*512,widths=[1]*512,cached=16128,
                                   submit=i,first=i+40,request=i) for i in range(34)])
        a,b=doc(1),doc(2)
        self.assertTrue(fan.pair(a,b)["exact_all"])
        b["rows"][2]["ids"][-1]=2
        b["rows"][3]["ids"][0]=2
        result=fan.pair(a,b)
        self.assertEqual(result["measured_exact"],30)
        self.assertFalse(result["exact_all"])
        self.assertEqual(result["requests"]["request-00"]["first_difference"],512)
        self.assertEqual(result["requests"]["request-01"]["first_difference"],1)
        with self.assertRaises(ValueError):
            fan.pair(a,a)
        b["rows"][3]["cached"]=32768
        with self.assertRaises(ValueError):
            fan.pair(a,b)

    def test_only_local_http(self):
        for url in ("http://example.test:8383","https://127.0.0.1:443","http://127.0.0.1:80/api"):
            with self.assertRaisesRegex(ValueError,"local endpoint"):
                fan.Gate(self.wire,url,"k",None,None,None,None)


if __name__=="__main__":
    unittest.main()
