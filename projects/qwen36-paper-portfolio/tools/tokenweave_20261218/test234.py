from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import threading
import time
import unittest
from urllib.request import Request
from split234 import Split as Burst,verify


class TestBurst(unittest.TestCase):
    def test_wave(self):
        class Server(ThreadingHTTPServer):
            request_queue_size=64

        # Deadlocks if the client waits for any response before sending all bodies.
        gate=threading.Barrier(32)
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*a):
                pass
            def do_POST(self):
                data=self.rfile.read(int(self.headers["Content-Length"]))
                gate.wait(15)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(sha256(data).digest())

        with Server(("127.0.0.1",0),Handler) as server:
            loop=threading.Thread(target=server.serve_forever,daemon=True)
            loop.start()
            port=server.server_port
            keys=list(range(32))
            sender=Burst(port,keys,lambda:None,time.perf_counter_ns)
            def call(key):
                sender.thread.key=key
                data=bytes([key])*(244394+key*2501)
                request=Request(f"http://127.0.0.1:{port}/v1/completions",data=data)
                start=time.perf_counter_ns()
                with sender.opener().open(request,timeout=35) as response:
                    self.assertEqual(response.read(),sha256(data).digest())
                return dict(key=key,submit_ns=start,done_ns=time.perf_counter_ns(),
                            request_sha256=sha256(data).hexdigest())
            release=time.perf_counter_ns()
            try:
                with ThreadPoolExecutor(max_workers=32) as pool:
                    receipts=list(reversed(list(pool.map(call,reversed(keys)))))
            finally:
                sender.close()
                server.shutdown()
                loop.join()
        trace=sender.report()
        self.assertGreater(verify(trace,keys,receipts,release),0)
        with self.assertRaises(ValueError):
            verify(trace[::-1],keys,receipts,release)
        with self.assertRaises(ValueError):
            verify([dict(trace[0],head=[0,1]),*trace[1:]],keys,receipts,release)
        receipts[0]["done_ns"]=trace[1]["begin"]
        with self.assertRaises(ValueError):
            verify(trace,keys,receipts,release)

    def test_no_duplicates(self):
        with self.assertRaises(ValueError):
            Burst(1234,[1]*32,None)
