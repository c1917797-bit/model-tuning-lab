"""S107. Compare fair per-ready-socket write quanta with the original S41 pump.

No change to the listener, barrier, HTTP, input order, admission or inference.
Only for the synthetic HTTP 422 receiver. Run one fresh process on yyp.
"""
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import sys
import textwrap

import wire41 as w
from wire41 import pump,check


def flow(quantum):
    check(quantum in (65536,131072,196608),"unknown quantum")
    old=pump.Wire._pump
    code=textwrap.dedent(inspect.getsource(old))
    anchor="count = sock.send(link.packet)"
    check(code.count(anchor)==1,"S41 method")
    ns=dict(old.__globals__,quantum=quantum)
    exec(compile(code.replace(anchor,"count = sock.send(link.packet[:quantum])"),
                 "<wire107>", "exec"),ns)
    return type("Capped",(pump.Wire,),{"_pump":ns["_pump"]})


def run(c):
    base=pump.Wire
    versions=[base,flow(65536),flow(131072),flow(196608)]
    samples=[[] for _ in versions]
    try:
        # Every transport takes each position twice. No early stop or retries.
        for cycle in range(8):
            for j in range(4):
                i=(cycle+(j if cycle<4 else -j))%4
                pump.Wire=versions[i]
                samples[i].append(w.burst(c,True))
    finally:
        pump.Wire=base
    return dict(order_only=True,synthetic_http_422=8*4*34,workload_body_match=True,
                server_inference=False,formal=False,throughput_claim=False,length=c.length,
                pairs_are_independent=False,
                order={label:pump.dispersion(s) for label,s in
                       zip(("original","64KiB","128KiB","192KiB"),samples)})


if __name__=="__main__":
    os.umask(0o077)
    os.environ["NO_PROXY"]=os.environ["no_proxy"]="127.0.0.1,localhost"
    d=Path(sys.argv[1]).resolve(strict=True)
    check(sha256(Path(pump.__file__).read_bytes()).hexdigest()==
          "9b7f741ffd8f73bf983288d7682c0812ca44429b0c9a414d0071fd017e966dde","S41 sender")
    print(json.dumps(run(w.prepare(d,65536)),sort_keys=True,allow_nan=False))
