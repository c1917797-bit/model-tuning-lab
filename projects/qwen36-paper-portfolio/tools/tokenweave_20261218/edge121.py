"""S121. Can a consumer feed the following O projection before its last row?

Read-only, on the S73 evidence host. No assumption of identical device time
origins across ranks. S33 and S71 measured whole kernels, not row releases.
All alternative timings below are hypothetical and retain the original last
row barrier, BA order and three-piece projection ordering.
"""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

import screen73 as s

PIN = "afcbba6952486c9d656f9b6d2c7a6f0a3bd2e93554253429b49c514221d84c95"
MODES = ("decode_first", "whole_request_limit", "uniform_prefill", "instant_first_two")
TOL = 1e-7


def need(condition, reason):
    if not condition:
        raise ValueError("S121 "+reason)


def layout(batch, length, n):
    """Map logical row positions onto the actual S21 twelve-zone selectors."""
    need(length in (32768,65536) and 2 <= len(batch) <= 32, "batch")
    flags = []
    for r,(_,start,q,draft) in enumerate(batch):
        prefill = start < length
        need(0 <= start and q > 0 and draft in (0,1) and
             ((not draft and start+q <= length) if prefill else q == 1+draft), "row ABI")
        flags.extend([r+1 if prefill else 0]*q)
    total = sum(bool(x) for x in flags)
    need(len(flags)==n and 7168<=n<=8064 and n%2==0 and 0<n-total<=62, "height")
    k = s.j.width(n)
    m = k//12
    counts = [0]*3
    endpoints = [0]*3
    leading = 0
    requests = [set() for _ in range(3)]
    for z in range(12):
        begin, end = (z*n+11)//12, ((z+1)*n+11)//12
        for i in range(begin,end):
            part = min(2,(i-begin)//m)
            if flags[i]:
                leading += 1
                counts[part] += 1
                endpoints[part] = leading
                requests[part].add(flags[i])
    need(k==384*((n+576)//1152) and sum(counts)==total and min(counts)>0 and
         0<endpoints[0]<endpoints[1]<endpoints[2]==total, "piece coverage")
    required = [len(set.union(*requests[:j+1])) for j in range(3)]
    return dict(prefill_rows=total,decode_rows=n-total,pieces=[k,k,n-2*k],
                cumulative_prefill_requests=required,
                prefill_by_piece=counts,last_required_prefill_1based=endpoints)


def release(e, i, shape, mode):
    """Favorable release lead vs observed next O begin, in rank-local ms."""
    need(i in (2,3,4,5) and mode in MODES, "edge or mode")
    tag = "fia" if i==2 else f"{i}/fla"
    begin = e[f"{i+1}/begin"] if i<5 else e["done"]
    a,b = e[tag+".start"],e[tag+".end"]
    need(0<=a<b<=begin+.002 and e[f"{i}/end"]<=a+.002, "consumer clock")
    if mode=="decode_first":
        # A nonempty prefill subset is required by every piece. No benefit
        # from a finished decode branch if prefill results remain atomic.
        return [0.]*3
    if mode=="whole_request_limit":
        # Unlike S66, use actual request membership, not only total height.
        # Grant an arbitrary last-finishing prefill, with all others ready
        # immediately. Once the ordered union needs every request, the last
        # prefill completion is unavoidable even under that relaxation.
        required = shape["cumulative_prefill_requests"]
        return [max(0.,begin-a) if x < required[2] else 0. for x in required]
    if mode=="instant_first_two":
        # First two full O inputs instantly ready at FIA/FLA launch. Credit
        # even the tail between kernel exit and the real next O boundary.
        return [max(0.,begin-a)]*2+[0.]
    # Streaming at a constant cost per prefill row, zero decode cost and
    # unchanged postprocessing latency per ready prefix. Not a measurement.
    return [(b-a)*(1-p/shape["prefill_rows"]) for p in shape["last_required_prefill_1based"]]


def propagate(e, layer, early):
    """Replay the next measured projection with its two streams and waits.

    Earliest input availability applies before the piece's original gather
    gap. Preserve all remaining E gaps after max(producer, previous event)
    as in critical33.restore_path. The following merge and consumer retain
    their durations, so Q2's advance is the advance of the complete edge.
    """
    need(layer in (3,4,5) and len(early)==3 and all(isfinite(x) for x in early)
         and early[0]>=early[1]>=early[2]==0., "unmeasured O or invalid leads")
    p = f"{layer}/"
    def at(k):
        return e[p+k]
    start = at("begin")
    advance = comm_advance = early[0]
    prev_main = prev_comm = start
    comm = []
    for j in range(9):
        name = ("o","mlp","q")[j//3]+"."+str(j%3)
        if j<3:
            # The prior piece's delayed finish and this piece's row barrier
            # are both binding. The last one still needs the entire batch.
            advance = min(advance,max(0.,prev_main-start)+early[j])
        else:
            left = at(f"wait.{j-3}.start")
            done, gain = comm[j-3]
            need(at(f"wait.{j-3}.end")+.002>=max(left,done), "missing wait")
            advance = max(left,done)-max(left-advance,done-gain)
        producer = at(name+".end")
        need(producer>=at(name+".start")-.002 and at(name+".start")+.002>=prev_main,
             "main order")
        if j<6:
            tag = f"ar{1+j//3}.{j%3}"
            end = at(tag+".end")
            need(at(tag+".start")+.002>=max(producer,prev_comm) and end>at(tag+".start"),
                 "collective order")
            comm_advance = max(producer,prev_comm)-max(producer-advance,prev_comm-comm_advance)
            prev_comm = end
            comm.append((end,comm_advance))
        prev_main = producer
    need(-TOL <= advance <= early[0]+TOL, "path bound")
    return max(0.,advance)


def rank(e, m, shape, mode):
    need(m["whole"]==e["done"] and e["attention7.start"]>e["done"] and
         not any(k.startswith("6/") for k in e), "O6 boundary or clock")
    leads = [release(e,i,shape,mode) for i in range(2,6)]
    # Only O3,O4,O5 have detailed clocks. O2 has no preceding consumer.
    gains = [propagate(e,i+1,leads[i-2]) for i in range(2,5)]
    # O6 lies outside O2->O6. For scale only, give the missing edge even
    # the whole next projection window, limited by the consumer's lead.
    tail = min(leads[-1][0],e["attention7.start"]-e["done"])
    need(m["whole"]>sum(gains)+tail, "double count")
    return gains, tail


def frame(sample, batch, length):
    shape = layout(batch,length,sample["n"])
    ranks = sample["ranks"]
    whole = [m["whole"] for _,m in ranks]
    need(len(whole)==4 and max(range(4),key=whole.__getitem__)==sample["slow"],"slow rank")
    values = {}
    for mode in MODES:
        changes = [rank(e,m,shape,mode) for e,m in ranks]
        after = [w-sum(g) for w,(g,_) in zip(whole,changes)]
        relaxed = [w-t for w,(_,t) in zip(after,changes)]
        slow = max(range(4),key=after.__getitem__)
        values[mode] = dict(three_edges_ms=max(whole)-max(after), slow_physical=slow+2,
            three_plus_O6_relaxation_ms=max(whole)-max(relaxed),
            relaxed_slow_physical=max(range(4),key=relaxed.__getitem__)+2,
            rank_local_O3_O4_O5_ms=[g for g,_ in changes],
            unmeasured_O6_allowance_ms=[t for _,t in changes])
    for k in ("three_edges_ms","three_plus_O6_relaxation_ms"):
        zero,atomic,stream,limit = (values[mode][k] for mode in MODES)
        need(abs(zero)<TOL and -TOL<=min(atomic,stream) and max(atomic,stream)<=limit+TOL,
             "identity or monotonicity")
    return dict(step=sample["step"],n=sample["n"],slow_physical=sample["slow"]+2,
                whole_ms=max(whole),shape=shape,cases=values)


def screen(group,length,target):
    need(target>0 and isfinite(target) and group["samples"],"budget")
    rows = [frame(x,group["trace"]["layout"][x["engine_step"]-1],length)
            for x in group["samples"]]
    summary = {}
    for mode in MODES:
        three = mean(r["cases"][mode]["three_edges_ms"] for r in rows)
        ceiling = mean(r["cases"][mode]["three_plus_O6_relaxation_ms"] for r in rows)
        summary[mode] = dict(three_edges_ms=three,three_plus_O6_relaxation_ms=ceiling,
                             still_needed_ms=max(0.,target-ceiling),covers_target=ceiling>=target)
    blocked = sum(r["shape"]["cumulative_prefill_requests"][0]==
                  r["shape"]["cumulative_prefill_requests"][2] for r in rows)
    return dict(owner=group["owner"],target_ms_per_cycle=target,frames=rows,
                first_piece_needs_all_prefills=blocked,
                measured_cycle_ms=mean(r["whole_ms"] for r in rows),summary=summary)


def run(d):
    prior = s.run(d)
    expected = s.c.blob(d/"tw73-screen.opOprF8V"/"report.json",PIN)
    need((json.dumps(prior,sort_keys=True,allow_nan=False)+"\n").encode()==expected,
         "S73 reread mismatch")
    small = s.c.historical(d,"Q32",s.c.Q32,s.j.c.cycle32.summarize)
    doc = json.loads(s.c.blob(d/s.RECOVERY/"report.json",s.PIN),object_pairs_hook=s.c.unique)
    large = s.c.rank_clocks(d.parent/s.OWNER/"Bobs",doc["observed"],s.c.Q64,
                            s.j.p.b.z.readers()[1],pins=doc["cycle"]["rank_sha256"])
    tiers = {}
    for name,length,group in (("Q32",s.c.Q32,small),("Q64",s.c.Q64,large)):
        base = prior["tiers"][name]
        out = screen(group,length,base["target_ms"])
        need(len(out["frames"])==base["samples"] and
             abs(out["measured_cycle_ms"]-base["measured_whole_ms"])<TOL,"cycle drift")
        tiers[name] = out
    return dict(tiers=tiers,source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                s73_sha256=PIN,source=prior["source"],formal=False,new_inference=False,
                measured_row_readiness=False,throughput_claim=False,numerical_gate_passed=False,
                cross_rank_feedback_modeled=False,resource_contention_modeled=False,
                all_alternatives_conditional=True,observed_next_O=[3,4,5],O6_events_available=False,
                assumptions=["Decode alone cannot complete any O piece. Prefill duration is fixed.",
                    "Whole requests may complete in any order, with all but one ready at kernel start.",
                    "Uniform prefill uses logical row order and fixed postprocessing latency.",
                    "Instant first two releases O0/O1 at FIA/FLA start and O2 at whole input readiness.",
                    "O6 has only a begin boundary. Its relaxation is separate, never a measured saving."])


if __name__=="__main__":
    need(len(sys.argv)==2,"evidence root")
    print(json.dumps(run(Path(sys.argv[1]).resolve(strict=True)),sort_keys=True,allow_nan=False))
