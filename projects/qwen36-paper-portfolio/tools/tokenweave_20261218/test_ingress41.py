"""Local loopback only. No NPU, vLLM, historical requests or weights.

python -B test_ingress41.py sample 6
The host-resident probe records full-body receipt order, not scheduler order.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import selectors
import socket
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import ingress41 as m
from test_fan21 import opener,request_case

WIRE = NS(request_case=request_case,opener=opener)


def receive(server,arrivals):
    """Single event loop. No response is possible until all 32 bodies arrive."""
    open_sockets = {}
    server.setblocking(False)
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(server,selectors.EVENT_READ)
            while len(arrivals) < m.WIDTH:
                ready = selector.select(10)
                if not ready:
                    raise TimeoutError("no concurrent burst")
                for event,_ in ready:
                    sock = event.fileobj
                    if sock is server:
                        new,addr = server.accept()
                        new.setblocking(False)
                        selector.register(new,selectors.EVENT_READ)
                        open_sockets[new] = (addr[1],bytearray())
                        continue
                    port,data = open_sockets[sock]
                    part = sock.recv(256*1024)
                    if not part:
                        raise ValueError("truncated HTTP")
                    data.extend(part)
                    split = data.find(b"\r\n\r\n")
                    if split<0:
                        continue
                    headers = data[:split].decode().split("\r\n")
                    size, = [int(x[15:]) for x in headers if x.lower().startswith("content-length:")]
                    if len(data)-split-4 == size:
                        selector.unregister(sock)
                        body = data[split+4:]
                        arrivals.append((port,json.loads(body)["case"],m.fc.sha(body)))
            for sock in open_sockets:
                sock.settimeout(3)
                sock.sendall(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 14\r\n\r\ndata: [DONE]\n\n")
    finally:
        for sock in open_sockets:
            sock.close()


def burst(size,candidate):
    arrivals = []
    deadline = NS(remaining=lambda:10)
    pins = {}
    # Use one high-resolution monotonic clock even on older Windows Pythons.
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as server, \
         patch.object(time,"monotonic_ns",time.perf_counter_ns), patch.object(m,"now",time.perf_counter_ns):
        root = Path(tmp)
        server.bind(("127.0.0.1",0))
        port = server.getsockname()[1]
        server.listen(64)
        url = f"http://127.0.0.1:{port}"
        gate = threading.Barrier(33,action=lambda:pins.update(release=time.monotonic_ns()))
        with ThreadPoolExecutor(max_workers=33) as pool, \
             (m.Wire(WIRE) if candidate else nullcontext(WIRE)) as wire:
            job = pool.submit(receive,server,arrivals)
            requests = [pool.submit(wire.request_case,url,k,"local",
                                    json.dumps(dict(case=k,payload="x"*size)).encode(),root,deadline,gate)
                        for k in m.KEYS]
            gate.wait(timeout=10)
            rows = [r.result() for r in requests]
            job.result()
            trace = wire.trace() if candidate else []
    if not all(r["ok"] for r in rows) or len(arrivals)!=32:
        raise ValueError("incomplete synthetic batch")
    return NS(trace=trace,release=pins["release"],rows=rows,arrivals=arrivals,port=port)


def sample(n):
    report = {}
    for size in (192*1024,384*1024):
        sequences = {"threads":[],"pump":[]}
        for i in range(n):
            for mode in ([False,True] if i%2==0 else [True,False]):
                r = burst(size,mode)
                if mode:
                    m.audit(r.trace,r.release,r.rows,r.port)
                sequences["pump" if mode else "threads"].append([k for _,k,_ in r.arrivals])
        report[size] = {k:m.dispersion(v) for k,v in sequences.items()}
    return report


class Contract(unittest.TestCase):
    def test_connections_barrier_and_mutation(self):
        r = burst(384*1024,True)
        self.assertEqual({(x["client_port"],x["key"],x["request_sha256"]) for x in r.trace},
                         set(r.arrivals))
        self.assertEqual(m.audit(r.trace,r.release,r.rows,r.port)["sockets"],32)
        for k,bad in (("connect_ns",r.release-1),("client_port",r.trace[1]["client_port"]),
                      ("request_sha256","changed"),("last_write_ns",min(x["first"] for x in r.rows)),
                      ("posted_ns",r.release-1)):
            with self.assertRaises(ValueError):
                m.audit([dict(r.trace[0],**{k:bad}),*r.trace[1:]],r.release,r.rows,r.port)

    def test_frozen_rank_metric(self):
        order = m.KEYS
        reverse = order[::-1]
        self.assertEqual(m.dispersion([order,reverse])["mean_inversions"],496)
        self.assertEqual(m.dispersion([order,order])["exact_pairs"],1)
        with self.assertRaises(ValueError):
            m.dispersion([order,[order[0]]*32])

    def test_refuse_non_loopback_and_barrier_bypass(self):
        wire = m.Wire(WIRE)
        with self.assertRaises(ValueError):
            wire.request_case("http://example.invalid",m.KEYS[0],"",None,None,None,object())
        with self.assertRaises(ValueError):
            wire.request_case("http://127.0.0.1:123",m.KEYS[0],"",None,None,None)

    def test_one_late_packet_does_not_gate_the_other_31(self):
        send = m.Wire.submit
        def late(pump,link,data):
            if link.key == m.KEYS[0]:
                for other in list(pump.links.values())[1:]:
                    self.assertTrue(other.sent.wait(5))
            return send(pump,link,data)
        with patch.object(m.Wire,"submit",late):
            run = burst(32*1024,True)
        trace = run.trace
        m.audit(trace,run.release,run.rows,run.port)
        self.assertLessEqual(max(x["last_write_ns"] for x in trace[1:]),trace[0]["posted_ns"])

    def test_reject_replay_and_unknown_launchers(self):
        source = m.identity()
        plan = dict(arm="Aobs",ingress41=source,pins={"timed_c32_client":source["wire"]},
                    diagnostic_only=True,formal_comparison=False,simultaneous=True,
                    free_admission=True,plugin_hashes={},
                    plugin_env=dict(VLLM_PLUGINS=m.fc.BASE+",q38_observe"))
        m.control(plan)
        m.control(dict(plan,arm="Bobs",plugin_env=dict(VLLM_PLUGINS=m.fc.BASE+",q38_observe,q38_weave")))
        for change in (dict(ordered_ms=30),dict(ordered_api_only=True),
                       dict(free_admission=False),dict(simultaneous=False),
                       dict(plugin_env=dict(VLLM_PLUGINS=m.fc.BASE+",q38_observe,unknown")),
                       dict(ingress41=dict(source,client="other")),dict(formal_comparison=True),
                       dict(plugin_hashes={"tw_wave.py":"unknown"})):
            with self.assertRaises(ValueError):
                m.control(dict(plan,**change))

    def test_receipt_requires_worker_observation(self):
        run = burst(32*1024,True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"Aobs"
            out = root/"client"
            out.mkdir(parents=True)
            source = m.identity()
            plan = dict(arm="Aobs",ingress41=source,pins={"timed_c32_client":source["wire"]},
                        port=run.port,diagnostic_only=True,formal_comparison=False,simultaneous=True,
                        free_admission=True,plugin_hashes={},
                        plugin_env=dict(VLLM_PLUGINS=m.fc.BASE+",q38_observe"))
            entry = root/"ENTRY_PLAN.json"
            entry.write_text(json.dumps(plan))
            (out/"INGRESS41.json").write_text(json.dumps(run.trace))
            summary = dict(owner=root.parent.name,plan_sha256=m.fc.sha(entry.read_bytes()),
                           http_submit_order=m.KEYS,first_seen_worker=m.KEYS[::-1])
            arm = dict(release=run.release,rows=[None,None]+run.rows,summary=summary)
            result = m.recheck(root,arm)
            self.assertFalse(result["scheduler_order_guaranteed"])
            self.assertEqual(result["worker_vs_input"]["mean_inversions"],496)
            (root/"q38_wave").mkdir()
            with self.assertRaises(ValueError):
                m.recheck(root,arm)


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="sample":
        print(json.dumps(sample(int(sys.argv[2]))))
    else:
        unittest.main()
