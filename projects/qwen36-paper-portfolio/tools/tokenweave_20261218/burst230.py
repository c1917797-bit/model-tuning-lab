"""Diagnostic BS32 transport. One release, 32 connections, no model feedback."""
from contextlib import contextmanager
from hashlib import sha256
from http.client import HTTPConnection
from threading import Barrier, Lock, local
from time import monotonic_ns
from unittest.mock import patch


def check(ok, label):
    if not ok:
        raise ValueError(label)


class Burst:
    """Issue a single FIFO burst in input enumeration order, with no response dependency."""
    def __init__(self, port, keys, fallback, clock=monotonic_ns):
        self.clock=clock
        self.port=port
        self.keys=tuple(keys)
        check(len(self.keys)==len(set(self.keys))==32 and 0<port<=65535,"BS32")
        self.request={}
        self.conns={}
        self.lock=Lock()
        self.gate=Barrier(32,action=self.send)
        self.trace=[]
        self.thread=local()
        self.fallback=fallback

    def opener(self):
        return self if getattr(self.thread,"key",None) in self.keys else self.fallback()

    def send(self):
        check(set(self.request)==set(self.keys),"incomplete burst")
        for key in self.keys:
            body,timeout=self.request[key]
            self.conns[key]=HTTPConnection("127.0.0.1",self.port,timeout=timeout)
            self.conns[key].connect()
        for key in self.keys:
            body,_=self.request[key]
            begin=self.clock()
            self.conns[key].request("POST","/v1/completions",body,
                    {"Content-Type":"application/json","Accept":"text/event-stream","Connection":"close"})
            self.trace.append((key,begin,self.clock()))

    @contextmanager
    def open(self,req,timeout):
        key=self.thread.key
        check(req.full_url==f"http://127.0.0.1:{self.port}/v1/completions" and
              req.get_method()=="POST" and type(req.data) is bytes and req.data and timeout>0,"request")
        with self.lock:
            check(key in self.keys and key not in self.request,"duplicate")
            self.request[key]=(req.data,timeout)
        self.gate.wait(timeout=min(30,timeout))
        with self.conns[key].getresponse() as response:
            yield response

    def close(self):
        for conn in self.conns.values():
            conn.close()

    def report(self):
        return [dict(key=k,body=sha256(self.request[k][0]).hexdigest(),begin=a,end=b)
                for k,a,b in self.trace]


def verify(records,keys,receipts,release):
    check(len(records)==len(keys)==len(receipts)==32 and len(set(keys))==32,"count")
    left=max(r["submit_ns"] for r in receipts)
    right=min(r["done_ns"] for r in receipts)
    check(0<release<=min(r["submit_ns"] for r in receipts) and left<right,"barrier")
    for x,k,r in zip(records,keys,receipts,strict=True):
        check(x["key"]==k==r["key"] and x["body"]==r["request_sha256"]
              and left<=x["begin"]<=x["end"]<right,"late or reordered")
        left=x["end"]
    return left-release


@contextmanager
def dispatch(t,port):
    transport=Burst(port,t.h.KEYS[2:],t.wire.opener)
    call=t.wire.request_case
    check(call.__globals__["opener"] is t.wire.opener,"unexpected transport")
    def request(base,key,*rest,**kwargs):
        transport.thread.key=key
        try:
            return call(base,key,*rest,**kwargs)
        finally:
            del transport.thread.key
    try:
        with patch.object(t.wire,"opener",transport.opener),patch.object(t.wire,"request_case",request):
            yield transport
    finally:
        transport.close()
