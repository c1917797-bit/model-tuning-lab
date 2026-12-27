import json
from pathlib import Path
import tempfile
import sys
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
            protocol_version="HTTP/1.1"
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
                buf=response(f"test-{self.client_address[1]}-{prompt[0]}")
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
                cfg.transport="burst"
                cfg.out=root/"burst"
                bench.run(cfg)
                other,second,stats=bench.checked(cfg.out)
                self.assertEqual(len(other["dispatch"]),32)
                self.assertGreaterEqual(stats["last_write_ms"],0)
                incompatible=list(fixtures)
                incompatible[-1]=(dict(other,round=3,arm="B"),second,stats)
                with self.assertRaisesRegex(ValueError,"cache mismatch"):
                    bench.compare(incompatible)
                cfg.arm="B"
                cfg.out=root/"burst-b"
                bench.run(cfg)
                pair=bench.check_pair(root/"burst",cfg.out)
                self.assertEqual(pair["free_exact_of_32"],32)
                self.assertFalse(pair["changed_widths"])
                self.assertIn("same_http_rank",pair)
                wire=cfg.out/"04.sse"
                before=wire.read_bytes()
                wire.write_bytes(before.replace(b'"token_ids":[1,2]',b'"token_ids":[3,2]',1))
                changed=json.loads((cfg.out/"run.json").read_bytes())
                changed["clocks"][4]["sse_sha256"]=bench.sha256(wire.read_bytes()).hexdigest()
                (cfg.out/"run.json").write_bytes(bench.encode(changed))
                pair=bench.check_pair(root/"burst",cfg.out)
                self.assertEqual(pair["different"],[dict(request=2,first_token=2)])
                with self.assertRaises(ValueError):
                    bench.check_pair(root/"trial",cfg.out)
                cfg.out=root/"burst"
                other["dispatch"][0]["body"]="tampered"
                (cfg.out/"run.json").write_bytes(bench.encode(other))
                with self.assertRaisesRegex(ValueError,"late or reordered"):
                    bench.checked(cfg.out)
                cfg.transport="split"
                cfg.arm="A"
                cfg.out=root/"first"
                bench.run(cfg)
                cfg.round=2
                cfg.out=root/"second"
                bench.run(cfg)
                result=bench.check_pair(root/"first",cfg.out,native=True)
                self.assertEqual(result["free_exact_of_32"],32)
                self.assertFalse(result["changed_widths"])
                self.assertNotIn("improvement_pct",result)
                self.assertGreaterEqual(result["A2"]["final_bytes_ms"],0)
                with self.assertRaises(ValueError):
                    bench.check_pair(root/"first",cfg.out)
                with self.assertRaises(ValueError):
                    bench.check_pair(root/"first",root/"first",native=True)
                with self.assertRaises(ValueError):
                    bench.check_pair(root/"trial",cfg.out,native=True)
                cfg.transport="bounded"
                cfg.out=root/"bounded"
                bench.run(cfg)
                self.assertGreater(bench.checked(cfg.out)[2]["last_write_ms"],0)
                with self.assertRaises(ValueError):
                    bench.check_pair(root/"first",cfg.out,native=True)
                if sys.platform.startswith("linux"):
                    cfg.transport="overlap"
                    cfg.out=root/"overlap"
                    bench.run(cfg)
                    trial,_,metrics=bench.checked(cfg.out)
                    self.assertGreater(metrics["last_write_ms"],0)
                    self.assertEqual(len(trial["dispatch"]),32)
                    trial["dispatch"][1]["suffix"]=trial["dispatch"][0]["prefix"]-1
                    (cfg.out/"run.json").write_bytes(bench.encode(trial))
                    with self.assertRaisesRegex(ValueError,"wire trace"):
                        bench.checked(cfg.out)
                cfg.out=root/"trial"
                f=cfg.out/"17.sse"
                f.write_bytes(f.read_bytes()[:-10])
                with self.assertRaises(ValueError):
                    bench.checked(cfg.out)
            finally:
                srv.shutdown()
                thread.join()
