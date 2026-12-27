import json
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from types import SimpleNamespace
import recheck226 as replay

bench=replay.bench


def response(rid):
    def line(obj):
        return b"data: "+bench.encode(dict(id=rid,**obj))+b"\n\n"
    body=[line(dict(choices=[dict(index=0,token_ids=[0])]))]
    body.extend(line(dict(choices=[dict(index=0,token_ids=[1,2])])) for i in range(255))
    body.append(line(dict(choices=[dict(index=0,token_ids=[3],finish_reason="length")])))
    body.append(line(dict(choices=[],usage=dict(prompt_tokens=32768,completion_tokens=512,
                                                prompt_tokens_details=dict(cached_tokens=16128)))))
    return b"".join(body)+b"data: [DONE]\n\n"


class Client(unittest.TestCase):
    def test_bad_wire(self):
        wire=response("x")
        for bad in (wire[:-10],wire+wire,wire.replace(b"length",b"stop"),wire.replace(b"[0]",b"[]"),
                    wire.replace(b'"index":0',b'"index":1')):
            with self.assertRaises(ValueError):
                bench.parse(bad)
        with self.assertRaises(ValueError):
            bench.packet([True]*32768,32768)
        with self.assertRaises(ValueError):
            bench.sample(wire,dict(start=1,end=500,tokens=list(range(2,259))),65536,True)

    def test_loopback(self):
        class Server(ThreadingHTTPServer):
            request_queue_size=64

        ready=threading.Barrier(32)
        class Endpoint(BaseHTTPRequestHandler):
            def log_message(self,*a):
                pass
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                prompt=body.pop("prompt")
                if body!=bench.PARAMS or len(prompt)!=32768 or self.path!="/v1/completions":
                    self.send_error(400)
                    return
                if prompt[0]>=2:
                    ready.wait(timeout=20)
                buf=response("test-"+str(prompt[0]))
                self.send_response(200)
                self.send_header("Content-Type","text/event-stream")
                self.send_header("Content-Length",str(len(buf)))
                self.end_headers()
                self.wfile.write(buf)
        with Server(("127.0.0.1",0),Endpoint) as srv,tempfile.TemporaryDirectory() as d:
            thread=threading.Thread(target=srv.serve_forever,daemon=True)
            thread.start()
            try:
                root=Path(d)
                inputs=root/"prompts"
                inputs.write_bytes(b"".join(bench.encode([i]+[0]*32767)+b"\n" for i in range(34)))
                cfg=SimpleNamespace(inputs=inputs,out=root/"trial",round=1,arm="A",
                                    length=32768,port=srv.server_port)
                self.assertEqual(bench.run(cfg)["apc_hit_tokens"],516096)
                run,rows,m=bench.checked(cfg.out)
                self.assertGreater(m["output_tok_s"],0)
                with self.assertRaises(FileExistsError):
                    bench.run(cfg)
                with self.assertRaises(ValueError):
                    bench.compare([(run,rows,m)]*6)
                fixtures=[]
                for i in range(1,4):
                    for arm in "AB":
                        records=[dict(z,response_id=f"{i}{arm}"+z["response_id"]) for z in rows]
                        fixtures.append((dict(run,round=i,arm=arm),records,m))
                self.assertEqual(bench.compare(fixtures)["median_improvement_pct"]["output_tok_s"],0)
                fixtures[-1][1][-1]["cached"]=0
                with self.assertRaises(ValueError):
                    bench.compare(fixtures)
                f=cfg.out/"17.sse"
                f.write_bytes(f.read_bytes()[:-10])
                with self.assertRaises(ValueError):
                    bench.checked(cfg.out)
            finally:
                srv.shutdown()
                thread.join()
