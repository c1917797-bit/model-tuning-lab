"""Synthetic Q64 APC tests with the original first22 site, four ranks and SSE."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import apc22 as apc
import test_launch22 as launcher
import test_observe

L, HIT = 65536, 64512


def prompts():
    p = [[i]*L for i in range(34)]
    p[28][:65052] = p[17][:65052]
    return p


def usage(n):
    return dict(prompt_tokens=L, completion_tokens=512, prompt_tokens_details=dict(cached_tokens=n))


class Counts(unittest.TestCase):
    def test_wire_vs_engine_and_metrics(self):
        rows = [dict(cached=HIT if i == 28 else 0) for i in range(34)]
        pressure = dict(apc_hits=HIT, apc_queries=32*L)
        engine = dict(context_rows=32*L-HIT, warmup_context_rows=2*L, excess_context_rows=0)
        self.assertEqual(apc.counters(rows, engine, pressure)["observed_context_rows"],2032640)
        for key in pressure:
            with self.assertRaises(ValueError):
                apc.counters(rows, engine, dict(pressure, **{key:0}))
        with self.assertRaises(ValueError):
            apc.counters(rows, dict(engine,context_rows=32*L), pressure)

    def test_no_future_or_incompatible_donor(self):
        p = prompts()
        counts = [0]*34
        counts[28] = HIT
        layout = [[[apc.obs.token_hash(v), c, L-c, 0]] for v,c in zip(p,counts)]
        d = apc.donors(p, layout, counts)
        self.assertEqual(d["shared_15_26"],65052)
        self.assertEqual(d["hits"]["request-26"]["compatible_prior"][0]["key"],"request-15")
        layout[17],layout[28] = layout[28],layout[17]
        with self.assertRaisesRegex(ValueError,"earlier"):
            apc.donors(p, layout, counts)
        layout[17],layout[28] = layout[28],layout[17]
        p[17][HIT-1] += 1
        layout[17][0][0] = apc.obs.token_hash(p[17])
        with self.assertRaisesRegex(ValueError,"earlier"):
            apc.donors(p, layout, counts)
        layout[28][0][1] = 0
        with self.assertRaisesRegex(ValueError,"APC start"):
            apc.donors(p, layout, counts)

    def test_pair_first_and_last(self):
        rows = [dict(request=str(i), cached=0, ids=[7]*512) for i in range(34)]
        other = deepcopy(rows)
        other[6]["ids"][0] = 8
        other[28]["ids"][511] = 9
        other[28]["cached"] = HIT
        out = apc.compare(rows,other)
        self.assertEqual(out["counts"]["measured"]["same_first_token"],31)
        self.assertEqual(out["counts"]["measured"]["same_all_tokens"],30)
        self.assertEqual(out["counts"]["changed_apc"]["same_all_tokens"],0)
        self.assertEqual(out["focus"]["request-26"]["first_difference"],512)
        with self.assertRaises(ValueError):
            apc.compare(rows,other[:-1])


class Reopen(unittest.TestCase):
    def setUp(self):
        self.fixture = launcher.Launch()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.ctx = self.fixture.setup_context()
        q64 = apc.launch.base.q64
        path = Path(apc.__file__).resolve().parents[3]/"sparse-prefix-ascend/tools/capacity_q64.py"
        self.cap = q64.load(path,q64.CAP)

    def observed(self, role, hit):
        # Alter the synthetic request before writing any traces. Remove already
        # cached prefill chunks in all ranks and the matching engine iterations.
        frames, cases, _ = test_observe.fixture(L)
        if hit:
            chunks = [f for f in frames if f["rows"][0][0] == 28 and f["rows"][0][1] < L]
            chunks[-1]["rows"][0][1:3] = [HIT,L-HIT]
            frames = [f for f in frames if f not in chunks[:-1]]
        shapes = [apc.obs.geometry(f["rows"],L) for f in frames]
        with patch.object(test_observe,"fixture",return_value=(frames,cases,shapes)):
            owner,_ = self.fixture.observed_files(self.ctx,role)
        root = owner/role
        p = prompts()
        mapping = dict(zip(map(apc.obs.token_hash,self.ctx.prompts),map(apc.obs.token_hash,p)))
        self.ctx.prompts = p
        for trace in [*(root/"q38_observe").glob("*.jsonl"),root/"q38_first22/rank-0.jsonl"]:
            entries = [json.loads(line) for line in trace.read_bytes().splitlines()]
            for record in entries[1:]:
                if "prompt" in record:
                    record["prompt"] = mapping[record["prompt"]]
                else:
                    for row in record["rows"]:
                        row[0] = mapping[row[0]]
            trace.write_text("".join(json.dumps(e)+"\n" for e in entries))
        hashes = []
        receipts = []
        for i,k in enumerate(apc.KEYS):
            path = root/"client"/k
            request = path/"request.json"
            request.write_text(json.dumps(dict(prompt=p[i])))
            hashes.append(apc.digest(request))
            sse = path/"response.sse"
            n = HIT if hit and i == 28 else 0
            if n:
                sse.write_bytes(sse.read_bytes().replace(b'"cached_tokens": 0',b'"cached_tokens": 64512'))
            receipt = path/"receipt.json"
            r = dict(apc.read(receipt), usage=[usage(n)], request_sha256=hashes[-1],
                     sse_sha256=apc.digest(sse))
            receipt.write_text(json.dumps(r))
            receipts.append(dict(r,usage=[usage(0)]))
        if role=="Aobs":
            self.ctx.raw = receipts
        samples = [dict(ns=1, phase="before", values=dict(prefix_cache_hits_total=0,
                      prefix_cache_queries_total=0,num_requests_running=0)),
                   dict(ns=10000, phase="after", values=dict(prefix_cache_hits_total=HIT if hit else 0,
                      prefix_cache_queries_total=32*L,num_requests_running=2))]
        (root/"capacity.jsonl").write_text("".join(json.dumps(s)+"\n" for s in samples))
        self.ctx.cap.pressure = self.cap.pressure
        self.ctx.cap.geometry = self.cap.geometry
        return owner, apc.fc.sha("".join(hashes).encode())

    def test_real_verifiers_preserve_original_rejection(self):
        a,pin = self.observed("Aobs",True)
        b,bpin = self.observed("Bobs",False)
        self.assertEqual(pin,bpin)
        with patch.dict(apc.fc.INPUTS,{L:("synthetic",pin,0)}):
            with self.assertRaisesRegex(ValueError,"raw response or APC"):
                apc.launch.inspect(self.ctx,a,"Aobs")
            result,rc = apc.report(self.ctx,a,b,"Bobs")
            self.assertEqual(rc,2)
            self.assertEqual(result["left"]["first_rows"],34)
            self.assertEqual(result["left"]["observed"]["matched_http_tokens"],34*512)
            self.assertEqual(result["left"]["cache"]["original_zero_apc_rejected"],["request-26"])
            self.assertEqual(result["left"]["cache"]["shared_15_26"],65052)
            self.assertFalse(result["right"]["original_apc_rejected"])
            self.assertEqual(result["native_vs_left"]["counts"]["measured"]["same_all_tokens"],32)
            self.assertEqual(result["left_vs_right"]["counts"]["measured"]["same_first_token"],31)
            self.assertEqual(result["left_vs_right"]["focus"]["request-04"]["first_difference"],1)
            self.assertEqual(result["right"]["rows_without_prior_coverage"],[])
            body = json.dumps(result,sort_keys=True,allow_nan=False)
            self.assertNotIn(apc.obs.token_hash([7]),body)
            self.assertNotIn("output_token_ids",body)
            with self.assertRaisesRegex(ValueError,"raw response or APC"):
                apc.launch.inspect(self.ctx,a,"Aobs")
            folder = a/"Aobs/client/request-26"
            r = apc.read(folder/"receipt.json")
            r["usage"] = [usage(HIT-1)]
            (folder/"receipt.json").write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError,"raw response or APC"):
                apc.case(folder,dict(ok=True),L,True)


if __name__=="__main__":
    unittest.main()
