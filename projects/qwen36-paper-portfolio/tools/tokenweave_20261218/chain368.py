"""One conditional handoff. No background polling of a finished server, no new lease."""
import json
import os
import subprocess as sp
import sys
import time
import canonical368 as c
from sequence366 import record, same_process
from canonical368 import B, HERE, PIN, base, job, require


def eligible(r,w,k):
    if not (B/f"q{k}-b2.json").exists():
        one=r.read(B/f"q{k}-b1.json")
        require(not one["full_admission"] or not one["http_matches_expected"],"second arm missing")
        return False
    rows=[r.read(B/f"q{k}-b{i}.json") for i in (1,2)]
    if not all(x["full_admission"] and x["http_matches_expected"] for x in rows):
        return False
    if not all(rows[1]["self"][name] for name in ("all_ids_equal","same_packet_widths","same_frames")):
        return False
    for i,rec in enumerate(c.prior(r,k),1):
        label=job.label(k,i,PIN)
        require(base.terminal(r,c.ROOT,label,w)==rec["scheduler"] and
                r.q.runner.tree(c.ROOT/rec["owner"]/"candidate")==rec["tree"],"candidate closure")
    return True


def main(pin):
    r,w,_=c.scope(pin)
    pred=r.read(B/"pid.json")
    require(pred["pin"]==PIN and pred["pid"]==4009134 and pred["ticks"]==752581122,"predecessor")
    record("waiting",pid=pred["pid"])
    while True:
        base.remaining(r,w,c.ROOT,"wait")
        buf=(B/"queue.log").read_bytes()
        if buf.endswith(b"\n") and json.loads(buf.splitlines()[-1])["event"]=="done":
            break
        require(same_process(pred),"predecessor unfinished")
        time.sleep(6)
    for k in (64,32):
        if not eligible(r,w,k):
            record("not_eligible",profile=k)
            continue
        time.sleep(24)
        record("request",profile=k)
        with (HERE/f"c{k}.readback").open("x") as f:
            sp.run([sys.executable,"-B",str(HERE/"canonical368.py"),"dispatch",str(k),pin],
                   stdout=f,check=True)
        a=r.read(HERE/f"c{k}.json")
        require(a==r.read(HERE/f"c{k}.readback"),"result")
        record("audited",profile=k,owner=a["native_owner"],
               full=[m["same_order_exact"] for m in a["compared_to_b"]])
    record("done")


if __name__=="__main__":
    os.umask(0o077)
    main(sys.argv[1])
