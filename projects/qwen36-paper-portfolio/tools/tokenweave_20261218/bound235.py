"""Limit outstanding bytes per loopback POST using normal TCP backpressure."""
import socket
from contextlib import contextmanager
from unittest.mock import patch
if __package__:
    from . import burst230
else:
    import burst230

verify=burst230.verify


class Bounded(burst230.Burst):
    """Submit all 32 without waiting for any HTTP response."""
    def send(self):
        burst230.check(set(self.request)==set(self.keys),"incomplete batch")
        for key in self.keys:
            body,timeout=self.request[key]
            begin=self.clock()
            conn=self.conns[key]=burst230.HTTPConnection("127.0.0.1",self.port,timeout=timeout)
            conn.connect()
            conn.sock.setsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF,8192)
            limit=conn.sock.getsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF)
            burst230.check(0<limit<=16384,"send buffer")
            conn.request("POST","/v1/completions",body,{"Content-Type":"application/json",
                         "Accept":"text/event-stream","Connection":"close"})
            self.trace.append((key,begin,self.clock()))


@contextmanager
def dispatch(t,port):
    with patch.object(burst230,"Burst",Bounded),burst230.dispatch(t,port) as sender:
        yield sender
