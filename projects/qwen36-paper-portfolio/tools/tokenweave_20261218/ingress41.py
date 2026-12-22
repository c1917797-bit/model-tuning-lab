"""Symmetric BS32 client transport diagnostic, no vLLM or scheduler hooks.

Use Wire(wire) as a context manager around the pinned collect() call. The
original request coroutine/thread, 33-way barrier, deadlines, release clock,
HTTP encoder, response path and SSE processing are retained. The TCP pump
starts on the first *post-release* request, opens independent nonblocking
sockets in the workload's enumeration, then services submitted packets by
socket readiness. No body waits for another body or for a reply. This does
not guarantee the same order across independent HTTP/1.1 connections.
"""
from errno import EINPROGRESS, EWOULDBLOCK, EALREADY
import http.client
from itertools import combinations
import json
from pathlib import Path
import select
import socket
import threading
from time import monotonic_ns as now
from urllib.parse import urlsplit

import fan21
from fan21 import bind, handler, fc, check

KEYS = tuple(fc.KEYS[2:])
WIDTH = len(KEYS)


class Outgoing(http.client.HTTPConnection):
    """Let http.client encode every byte, with one owner for socket writes."""
    def __init__(self, host, timeout, link):
        super().__init__(host,timeout=timeout)
        self.link = link
        self.packet = bytearray()

    def connect(self):
        raise RuntimeError("implicit reconnect")

    def send(self,data):
        check(isinstance(data,bytes) and self.sock is None, "unexpected HTTP write")
        self.packet.extend(data)

    def getresponse(self):
        header,sep,body = self.packet.partition(b"\r\n\r\n")
        check(sep and header.startswith(b"POST /v1/completions HTTP/1.1\r\n")
              and body == self.link.body, "request bytes changed")
        self.sock = self.link.pump.submit(self.link, bytes(self.packet))
        self.sock.settimeout(self.timeout)
        return super().getresponse()


class Link:
    def __init__(self,pump,key):
        self.pump, self.key = pump,key
        self.sent = threading.Event()
        self.sock = self.packet = None
        self.meta = dict(key=key,writes=0)

    def opener(self,*args,**kwargs):
        client = self.pump.original.opener(*args,**kwargs)
        http_handler = handler(client)

        def take(host,timeout,**kw):
            check(host == self.pump.host and not kw and "claimed_ns" not in self.meta,
                  "redirect or duplicate connection")
            self.meta["claimed_ns"] = now()
            return Outgoing(host,timeout,self)

        def post(req):
            check(req.get_method() == "POST" and req.host == self.pump.host,
                  "unexpected HTTP target")
            return http_handler.do_open(take,req)

        http_handler.http_open = post
        return client

    def wait(self,timeout=None):
        self.body = self.folder.read_bytes()
        self.meta.update(body_bytes=len(self.body),request_sha256=fc.sha(self.body),encoded_ns=now())
        ticket = self.pump.gate.wait(timeout)
        self.meta["wake_ns"] = now()
        return ticket

    def abort(self):
        self.pump.gate.abort()


class Wire:
    """One transport per arm. Pass through the two original serial warmups."""
    def __init__(self,wire):
        self.original = wire
        self.links = {k:Link(self,k) for k in KEYS}
        self.lock = threading.Lock()
        self.thread = self.gate = self.error = None
        self.stop = threading.Event()

    def __getattr__(self,key):
        return getattr(self.original,key)

    def __enter__(self):
        self.rx,self.tx = socket.socketpair()
        return self

    def __exit__(self,*exc):
        self.stop.set()
        try:
            if self.thread is not None:
                self.tx.sendall(b"x")
                self.thread.join()
        finally:
            self.rx.close()
            self.tx.close()
        if not exc[0]:
            check(not self.error and all(x.sent.is_set() for x in self.links.values()),
                  "incomplete network transmission")

    def request_case(self,base,key,alias,body,out,deadline,barrier=None):
        if barrier is None:
            check(key in fc.KEYS[:2], "measured request without barrier")
            return self.original.request_case(base,key,alias,body,out,deadline)
        url = urlsplit(base)
        check(url.scheme == "http" and url.netloc == f"127.0.0.1:{url.port}" and
              url.port and not url.path and not url.query and not url.fragment,
              "loopback only")
        link = self.links[key]
        with self.lock:
            if self.gate is None:
                self.gate,self.deadline = barrier,deadline
                self.host,self.addr = url.netloc,("127.0.0.1",url.port)
            check(self.gate is barrier and self.gate.parties == WIDTH+1 and
                  self.deadline is deadline and self.host == url.netloc and
                  not hasattr(link,"folder"), "cohort drift")
            link.folder = out/key/"request.json"
        request = bind(self.original.request_case,opener=link.opener)
        try:
            return request(base,key,alias,body,out,deadline,link)
        except BaseException:
            self.stop.set()
            barrier.abort()
            self.tx.sendall(b"x")
            raise

    def submit(self,link,packet):
        with self.lock:
            check("wake_ns" in link.meta and link.packet is None, "premature or repeated POST")
            link.meta["posted_ns"] = now()
            link.packet = memoryview(packet)
            if self.thread is None:
                self.thread = threading.Thread(target=self._pump, name="http41")
                self.thread.start()
            self.tx.sendall(b"+")
        check(link.sent.wait(self.deadline.remaining()), "write timeout")
        if self.error is not None:
            raise RuntimeError("network pump failed") from self.error
        return link.sock

    def _pump(self):
        pending = {}
        try:
            # Never wait for connect or any request to finish in this loop.
            for link in self.links.values():
                sock = link.sock = socket.socket()
                pending[sock] = link
                sock.setblocking(False)
                sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
                link.meta["connect_ns"] = now()
                code = sock.connect_ex(self.addr)
                check(code in (0,EINPROGRESS,EWOULDBLOCK,EALREADY,10035), "connect error")
                link.meta.update(client_port=sock.getsockname()[1],server_port=self.addr[1])
            while pending:
                check(not self.stop.is_set(), "aborted client")
                ready = [sock for sock,x in pending.items() if x.packet is not None]
                r,w,failed = select.select([self.rx],ready,ready,self.deadline.remaining())
                check((r or w) and not failed, "socket error or timeout")
                if r:
                    self.rx.recv(WIDTH+1)
                for sock in w:
                    link = pending[sock]
                    check(sock.getsockopt(socket.SOL_SOCKET,socket.SO_ERROR) == 0, "connect failed")
                    at = now()
                    try:
                        count = sock.send(link.packet)
                    except BlockingIOError:
                        continue
                    check(count>0, "empty write")
                    link.meta.setdefault("first_write_ns",at)
                    link.meta["writes"] += 1
                    link.packet = link.packet[count:]
                    if not link.packet:
                        link.meta["last_write_ns"] = now()
                        del pending[sock]
                        link.sent.set()  # SSE reader for this socket proceeds immediately.
        except BaseException as exc:
            self.error = exc
            for sock in pending:
                sock.close()
            for link in self.links.values():
                link.sent.set()

    def trace(self):
        check(self.thread is not None and not self.error and all(x.sent.is_set()
              for x in self.links.values()), "no complete client evidence")
        return [dict(x.meta) for x in self.links.values()]


def audit(trace,release,rows,port):
    """rows is the 32 measured fc.case results, in frozen workload order."""
    check(len(trace)==len(rows)==WIDTH and len({x["client_port"] for x in trace})==WIDTH
          and type(release) is int and release>0, "HTTP cohort")
    for key,x,r in zip(KEYS,trace,rows):
        check(x["key"]==key and x["request_sha256"]==r["request"] and
              x["server_port"]==port and 0<x["client_port"]<65536 and
              x["body_bytes"]>0 and x["writes"]>0, "socket or payload")
        times = [x["encoded_ns"],release,x["wake_ns"],r["submit"],x["claimed_ns"],
                 x["posted_ns"],x["first_write_ns"],x["last_write_ns"],r["first"],r["end"]]
        check(all(type(t) is int and t>0 for t in times) and times==sorted(times),
              "request or SSE chronology")
    last = max(x["last_write_ns"] for x in trace)
    check(release <= min(x["posted_ns"] for x in trace) <= min(x["connect_ns"] for x in trace)
          and max(x["connect_ns"] for x in trace) <= min(x["first_write_ns"] for x in trace)
          and last < min(r["first"] for r in rows), "early connect or partial release")
    return dict(release_to_last_write_ms=(last-release)/1e6,
                writes=sum(x["writes"] for x in trace),
                sockets=WIDTH, worker_order_known=False, diagnostic_only=True)


def dispersion(orders):
    """Rank disagreement, computed only after independent batches have finished."""
    check(len(orders)>=2 and all(len(x)==WIDTH and set(x)==set(KEYS) for x in orders),
          "need complete rank orders")
    inversions, same = [], []
    for a,b in combinations(orders,2):
        rank = {key:i for i,key in enumerate(b)}
        inversions.append(sum(rank[x]>rank[y] for x,y in combinations(a,2)))
        same.append(sum(x==y for x,y in zip(a,b)))
    return dict(runs=len(orders),pairs=len(same),mean_same_rank=sum(same)/len(same),
                mean_inversions=sum(inversions)/len(same),max_inversions=WIDTH*(WIDTH-1)//2,
                exact_pairs=same.count(WIDTH))


def identity():
    """Include this object in both fresh diagnostic plans under 'ingress41'."""
    return dict(client=fc.sha(Path(__file__).read_bytes()),
                helper=fc.sha(Path(fan21.__file__).read_bytes()),
                wire="6fe4e5ff4545d777381b44fe15799a981a3ca88a884ec4de5bf5ea32d14d3528",
                simultaneous=True, diagnostic_only=True)


def control(plan):
    env = plan["plugin_env"]
    expected = fc.BASE+",q38_observe"+(",q38_weave" if plan["arm"]=="Bobs" else "")
    check(plan["ingress41"] == identity() and plan["pins"]["timed_c32_client"] == identity()["wire"]
          and plan["diagnostic_only"] is True and plan["formal_comparison"] is False
          and plan["simultaneous"] is True and plan["free_admission"] is True
          and not any(k in plan for k in ("ordered_ms","ordered_api_only","natural_replay"))
          and "Q38_WAVE" not in env and "tw_wave.py" not in plan["plugin_hashes"]
          and plan["arm"] in ("Aobs","Bobs") and env["VLLM_PLUGINS"] == expected,
          "not a free diagnostic")


def q64_collector(original):
    """Wrap ctx.cap.collect on a private launch context, never a service module.

    The caller must pin the new client and common diagnostic launcher in both
    plans. Older plans, historical controls and explicitly ordered runs fail.
    """
    def collect(run,wire,rows,port,root,until):
        plan = json.loads((root/"ENTRY_PLAN.json").read_bytes())
        control(plan)
        check(fc.sha(Path(wire.__file__).read_bytes()) == identity()["wire"] and
              tuple(run.KEYS) == tuple(fc.KEYS) and plan["port"] == port, "wire or key identity")
        with Wire(wire) as client:
            original(run,client,rows,port,root,until)
        with (root/"client/INGRESS41.json").open("x", encoding="utf-8") as out:
            json.dump(client.trace(),out,sort_keys=True)
    return collect


def recheck(root,arm):
    """After the original launch, inventory, HTTP and four-rank observer audits."""
    plan = json.loads((root/"ENTRY_PLAN.json").read_bytes())
    control(plan)
    check(root.parent.name == arm["summary"]["owner"] and
          fc.sha((root/"ENTRY_PLAN.json").read_bytes()) == arm["summary"]["plan_sha256"]
          and not (root/"q38_wave").exists(), "mixed owners or ordered evidence")
    trace = json.loads((root/"client/INGRESS41.json").read_bytes())
    network = audit(trace,arm["release"],arm["rows"][2:],plan["port"])
    worker = arm["summary"]["first_seen_worker"]
    network.update(worker_order_known=True, scheduler_order_guaranteed=False,
                   worker_vs_input=dispersion([KEYS,worker]),
                   worker_vs_submit=dispersion([arm["summary"]["http_submit_order"],worker]))
    return network
