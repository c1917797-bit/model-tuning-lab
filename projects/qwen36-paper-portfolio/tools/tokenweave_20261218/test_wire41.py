"""Synthetic fixtures only. No private prompts or successful service replies."""
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as NS
from urllib.error import HTTPError
import urllib.request
import unittest
from unittest.mock import patch

from test_fan21 import opener
import wire41 as w


def request_case(base,key,alias,body,out,deadline,barrier=None):
    folder = out/key
    folder.mkdir()
    (folder/"request.json").write_bytes(body)
    request = urllib.request.Request(base+"/v1/completions",data=body,
                                     headers={"Content-Type":"application/json"})
    client = opener()
    if barrier is not None:
        barrier.wait(timeout=10)
    submit = time.monotonic_ns()
    try:
        client.open(request,timeout=10)
    except HTTPError as exc:
        with exc:
            if exc.headers.get("X-Diagnostic") != "wire41-no-inference":
                raise ValueError("unmarked response")
            rec = dict(http_status=exc.code,key=key,submit_ns=submit,error="controlled HTTP failure",
                       request_sha256=w.fc.sha(body),output_token_ids=[])
            (folder/"receipt.json").write_text(json.dumps(rec))
        return dict(ok=False)
    raise AssertionError("a synthetic request succeeded")


def fixture(length):
    bodies = [json.dumps({"model":"fixture","prompt":[k]*length}).encode() for k in range(34)]
    wire = NS(opener=opener,request_case=request_case,Deadline=lambda *_:NS(remaining=lambda:10))
    return NS(alias="fixture",wire=wire,rows=bodies,length=length,pins=[w.fc.sha(b) for b in bodies])


class WireTest(unittest.TestCase):
    def test_same_34_fixtures_across_both_transports(self):
        for length in (32768,65536):
            c = fixture(length)
            for candidate in (False,True):
                order = w.burst(c,candidate)
                self.assertEqual(len(order),32)
                self.assertEqual(set(order),set(w.KEYS[2:]))

    def test_alternation_and_no_claim_or_raw_data(self):
        c = fixture(5)
        with patch.object(w,"burst",return_value=w.KEYS[2:]) as collect:
            result = w.run(c,3)
        self.assertEqual([x.args[1] for x in collect.call_args_list],[False,True,True,False,False,True])
        self.assertEqual(result["synthetic_http_422"],204)
        self.assertFalse(any(result[k] for k in ("worker_observed","model_run","formal","throughput_claim")))
        self.assertNotRegex(json.dumps(result),r"[a-f0-9]{64}|request-\d\d|prompt|token_ids|tps|latency")
        with self.assertRaises(ValueError):
            w.run(c,1)

    def test_refuse_duplicate_missing_wrong_status_and_early_reply(self):
        c = fixture(8)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            received = []
            for i,(key,pin,body) in enumerate(zip(w.KEYS,c.pins,c.rows)):
                (out/key).mkdir()
                (out/key/"request.json").write_bytes(body)
                item = dict(key=key,submit_ns=i*2 if i<2 else 4,request_sha256=pin,http_status=422,
                            error="controlled",output_token_ids=[])
                (out/key/"receipt.json").write_text(json.dumps(item))
                received.append((100+i,pin,2*i+1 if i<2 else 5,len(body)))
            done = [2,4]+[7]*32
            self.assertEqual(w.audit(c,out,received,4,done,None,80),list(w.KEYS[2:]))
            for wrong in (received[:-1],received[:-1]+[received[3]],
                          received[:-1]+[(1000,c.pins[-1],8,1)]):
                with self.assertRaises(ValueError):
                    w.audit(c,out,wrong,4,done,None,80)
            (out/key/"receipt.json").write_text(json.dumps(dict(item,http_status=200)))
            with self.assertRaises(ValueError):
                w.audit(c,out,received,4,done,None,80)


if __name__=="__main__":
    unittest.main()
