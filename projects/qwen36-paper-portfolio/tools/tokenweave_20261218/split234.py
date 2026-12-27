"""Two-phase HTTP writes for a freely scheduled server, no feedback or sleeps."""
from contextlib import contextmanager
from unittest.mock import patch
if __package__:
    from . import burst230
else:
    import burst230

Burst, HTTPConnection, check=burst230.Burst, burst230.HTTPConnection, burst230.check


class Split(Burst):
    """Use one ordinary Content-Length body per connection, ending in a short burst."""

    def send(self):
        check(set(self.request)==set(self.keys),"incomplete batch")
        self.starts={}
        for key in self.keys:
            body,timeout=self.request[key]
            check(len(body)>1,"body")
            self.starts[key]=[self.clock()]
            conn=self.conns[key]=HTTPConnection("127.0.0.1",self.port,timeout=timeout)
            conn.connect()
            conn.request("POST","/v1/completions",body[:-1],{
                "Content-Type":"application/json","Accept":"text/event-stream",
                "Connection":"close","Content-Length":str(len(body))})
            self.starts[key].append(self.clock())
        for key in self.keys:
            begin=self.clock()
            self.conns[key].send(self.request[key][0][-1:])
            self.trace.append((key,begin,self.clock()))

    def report(self):
        return [dict(r,head=self.starts[r["key"]]) for r in super().report()]


def verify(records,keys,receipts,release):
    span=burst230.verify(records,keys,receipts,release)
    left=max(r["submit_ns"] for r in receipts)
    for x in records:
        a,b=x["head"]
        check(left<=a<=b<=records[0]["begin"],"invalid prefix timing")
        left=b
    return span


@contextmanager
def dispatch(t,port):
    with patch.object(burst230,"Burst",Split),burst230.dispatch(t,port) as sender:
        yield sender
