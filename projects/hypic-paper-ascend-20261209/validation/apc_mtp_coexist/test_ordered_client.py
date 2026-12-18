"""Synthetic, local-only transport. No model or network."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest

import ordered_client as oc


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f)


def receipt(folder, key, prompt, submit, first, done):
    root = folder/key
    root.mkdir()
    raw = json.dumps(dict(prompt=prompt)).encode()
    chunks = [[2]]+[[3, 5]]*255+[[1]]
    usage = dict(prompt_tokens=32768, completion_tokens=512,
                 prompt_tokens_details=dict(cached_tokens=0 if key=="warmup-00" else 16128))
    events = [dict(id=key, choices=[dict(token_ids=c, index=0, finish_reason="length" if j==256 else None)])
              for j, c in enumerate(chunks)]+[dict(id=key, usage=usage, choices=[])]
    wire = b"".join(b"data: "+json.dumps(e).encode()+b"\n\n" for e in events)+b"data: [DONE]\n"
    (root/"request.json").write_bytes(raw)
    (root/"response.sse").write_bytes(wire)
    write(root/"receipt.json", dict(key=key, http_status=200, submit_ns=submit, done_ns=done,
          response_id=key, error=None, finish_reasons=["length"],
          output_token_ids=[t for c in chunks for t in c],
          events=[dict(received_ns=first+j, token_ids=c) for j,c in enumerate(chunks)],
          request_sha256=hashlib.sha256(raw).hexdigest(), sse_sha256=hashlib.sha256(wire).hexdigest()))


def logs(root, gen=64):
    frames = [(1, 32768, 0, 0), (0, 0, 1, 1), (1, 16640, 0, 0), (0, 0, 1, 1),
              (32, 532480, 0, 0), (0, 0, 32, gen)]
    (root/"server.stdout").write_text("".join(
        f"Iteration({i}): {n} context requests, {t} context tokens, {b} generation requests, "
        f"{q} generation tokens\n" for i,(n,t,b,q) in enumerate(frames)))
    (root/"server.stderr").touch()


class FakeMetrics:
    history = []

    def __init__(self, *args):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def start(self):
        self.history.append("start")

    def finish(self):
        self.history.append("finish")

    def sample(self, point):
        self.history.append(point)


class Diagnostic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = TemporaryDirectory()
        root = Path(cls.folder.name)
        cls.ref, cls.out = root/"A"/"client", root/"B"/"client"
        cls.ref.mkdir(parents=True)
        cls.out.parent.mkdir()
        rows = [[i]*32768 for i in range(34)]
        for i,(key,prompt) in enumerate(zip(oc.KEYS,rows)):
            start = i*1000
            first = start+1 if i < 2 else 100_000-i*1000
            receipt(cls.ref, key, prompt, start, first, first+500)
        write(cls.ref/"CLIENT_RESULT.json", dict(error=None, release_ns=1800, concurrency=32,
              warmups=[dict(ok=True)]*2, measured=[dict(ok=True)]*32))
        logs(cls.ref.parent)
        logs(cls.out.parent)

        def request_case(base, key, alias, prompt, out, deadline, gate=None):
            if gate:
                gate.wait(timeout=10)
            start = time.monotonic_ns()
            if gate:
                first = start+5_000_000_000
                end = first+500
            else:
                first = end = start
            receipt(out, key, prompt, start, first, end)
            return dict(key=key, ok=True)

        client = SimpleNamespace(Deadline=lambda *a:SimpleNamespace(remaining=lambda:15),
                                 Metrics=FakeMetrics, request_case=request_case)
        h = SimpleNamespace(KEYS=oc.KEYS, ALIAS="test", write=write, check=oc._check)
        oc.collect_ordered(h, client, "test", rows, cls.out, 15, cls.ref)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_reverse_order_real_barrier(self):
        v = oc.verify_order(self.ref, self.out)
        self.assertTrue(v["diagnostic_match"])
        self.assertFalse(v["same_schedule_certified"])
        self.assertFalse(v["formal_comparison"])
        self.assertEqual(v["request_order_sha256"],
                         [oc._read(self.ref/k/"receipt.json")["request_sha256"] for k in reversed(oc.KEYS[2:])])
        client = oc._read(self.out/"CLIENT_RESULT.json")
        self.assertEqual([x["key"] for x in client["measured"]], oc.KEYS[2:])
        self.assertEqual(FakeMetrics.history, ["before","start","finish","after"])

    def test_geometry_failure_is_reported(self):
        try:
            logs(self.out.parent, 63)
            report = oc.verify_order(self.ref, self.out)
            self.assertTrue(report["full_token_match"])
            self.assertFalse(report["diagnostic_match"])
            self.assertEqual(report["first_geometry_difference"], 2)
        finally:
            logs(self.out.parent)

    def test_unbound_sse_rejected(self):
        path = self.out/"request-00"/"response.sse"
        old = path.read_bytes()
        try:
            path.write_bytes(old+b"\n")
            with self.assertRaisesRegex(ValueError, "bad stream"):
                oc.verify_order(self.ref, self.out)
        finally:
            path.write_bytes(old)

    def test_tied_reference_rejected(self):
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            oc._rank([dict(first=1,sha=str(i)) for i in range(34)], "first")

    def test_shorter_packet_sequence(self):
        self.assertEqual(oc._diff([1, 2], [1, 2, 1]), 3)
        self.assertEqual(oc._diff([1, 2, 1], [1, 1, 2]), 2)

    def test_order_plan_tampering(self):
        path = self.out/"ORDER_PLAN.json"
        old = path.read_bytes()
        try:
            plan = json.loads(old)
            plan["release_times_ns"][1] = plan["release_times_ns"][0]
            path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "release"):
                oc.verify_order(self.ref, self.out)
        finally:
            path.write_bytes(old)


if __name__ == "__main__":
    unittest.main()
