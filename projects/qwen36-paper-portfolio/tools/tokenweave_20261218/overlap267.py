"""Exercise standard HTTP 100-continue and bounded TCP segments before the remaining writes."""
from contextlib import contextmanager
from hashlib import sha256
from http.client import HTTPConnection
from threading import Barrier, Event, get_ident
from unittest.mock import patch
import socket
import http.client
if __package__:
    from . import burst230
else:
    import burst230

check=burst230.check


class Overlap(burst230.Burst):
    """Client diagnostic. No timing sleeps and no server or model feedback."""
    head=16*1024

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.ready=Barrier(32)
        self.turn=[Event() for _ in range(33)]
        self.turn[0].set()
        self.gate=Barrier(32)
        self.stamps={}

    @contextmanager
    def open(self,req,timeout):
        key=self.thread.key
        data=req.data
        check(req.full_url==f"http://127.0.0.1:{self.port}/v1/completions" and
              req.get_method()=="POST" and type(data) is bytes and len(data)>self.head and timeout>0,"request")
        i=self.keys.index(key)
        with self.lock:
            check(key not in self.request,"duplicate")
            self.request[key]=(data,timeout)
            conn=self.conns[key]=HTTPConnection("127.0.0.1",self.port,timeout=timeout)
        try:
            self.gate.wait(timeout=min(30,timeout))
            start=self.clock()
            stream=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
            conn.sock=stream
            stream.settimeout(timeout)
            stream.setsockopt(socket.IPPROTO_TCP,socket.TCP_MAXSEG,1448)
            stream.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            stream.connect(("127.0.0.1",self.port))
            mss=stream.getsockopt(socket.IPPROTO_TCP,socket.TCP_MAXSEG)
            check(0<mss<=1448,"MSS")
            conn.sock.setsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF,8192)
            limit=conn.sock.getsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF)
            check(0<limit<=16384,"TCP send buffer")
            conn.putrequest("POST","/v1/completions")
            for name,value in (("Connection","close"),("Content-Type","application/json"),
                               ("Accept","text/event-stream"),("Content-Length",str(len(data)))):
                conn.putheader(name,value)
            conn.putheader("Expect","100-continue")
            conn.endheaders()
            with stream.makefile("rb") as handshake:
                status=handshake.readline(4096)
                check(status.strip()==b"HTTP/1.1 100 Continue","continue")
                check(len(http.client.parse_headers(handshake))==0,"handshake")
            accepted=self.clock()
            split=self.head
            begin=self.clock()
            conn.send(data[:split])
            prefix=self.clock()
            self.ready.wait(timeout=min(30,timeout))
            check(self.turn[i].wait(timeout=min(30,timeout)),"incomplete handoff")
            suffix=self.clock()
            conn.send(data[split:])
            end=self.clock()
            self.stamps[key]=dict(key=key,body=sha256(data).hexdigest(),tid=get_ident(),
                start=start,begin=begin,prefix=prefix,suffix=suffix,end=end,size=len(data),
                prefix_bytes=split,buffer=limit,mss=mss,accepted=accepted)
            self.turn[i+1].set()
        except BaseException:
            self.gate.abort()
            self.ready.abort()
            raise
        check(self.turn[-1].wait(timeout=min(30,timeout)),"batch write not complete")
        with conn.getresponse() as r:
            yield r

    def report(self):
        return [self.stamps[k] for k in self.keys]


def verify(records,keys,receipts,release):
    check(len(records)==len(keys)==len(receipts)==len(set(keys))==32 and
          len({x["tid"] for x in records})==32,"32 independent clients")
    start=max(r["submit_ns"] for r in receipts)
    stop=min(r["done_ns"] for r in receipts)
    check(0<release<=min(r["submit_ns"] for r in receipts)<=start<stop,"overlap")
    boundary=max(x["prefix"] for x in records)
    for k,x,r in zip(keys,records,receipts,strict=True):
        check(k==x["key"]==r["key"] and x["body"]==r["request_sha256"] and
              0<x["buffer"]<=16384 and 0<x["prefix_bytes"]==Overlap.head<x["size"] and
              0<x["mss"]<=1448 and start<=x["start"]<=x["accepted"]<=x["begin"]<x["prefix"]<=boundary<=x["suffix"]<x["end"]<stop,
              "wire trace")
        boundary=x["end"]
    return boundary-release


@contextmanager
def dispatch(t,port):
    with patch.object(burst230,"Burst",Overlap),burst230.dispatch(t,port) as sender:
        yield sender
