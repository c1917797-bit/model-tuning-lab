"""Read the failed S41 ordered APC branch. No service, device or admission.

ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python3 -B apc45.py H B_OWNER/Bobs R_OWNER/Aobs
Exit 2 denotes a reconstructed rejection. Exit 1 denotes insufficient evidence.
Only aggregate results, request names, geometry and file digests may leave yyp.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace as NS

B = "tw41-c3b.DLbb60jg"
R = "tw41-c3r.Td8TZNNa"
R_LIST = "0cdb574c4f13e41e060f51049dbef8cbc40e3848f78662c71f18856000ae7873"
B_AUDIT = "3eecc9ac30064c0df8c11aa01dfb02ad7e4e350a0f512192c37fdbe1137cf721"
PROOF = "cad33a1adc7b40c7c1b4847446be0dc7e97a1cfc5b1dfccaa536d476aef1f6e8"
LAUNCH = "c370ffe18bf5f50ac16aa54666c793ef72caec4b54982676fbcb42b82dbb25eb"
PINS = {
    "observe41.py":"c5f5ad646af83ec1a8118dd87c9669b5299aa1c89566651aeb54dfa37f0e46c5",
    "cache41.py":"e572e0e870abdc602e6533488f53a2949250a0dfb2beaacd98b5d4e2d6b54b0b",
    "cache41_probe.py":"75f8f902f2b410e4d3dd9b4e9c96710861255be822eb72c20750a8bdb789c9cf",
}
READERS = {
    "apc22.py":"a438803075e9e4c3589fc16ed5baba588735a741ba4ee4c260e0ce7ff5ac4919",
    "audit_observe.py":"eb460aaa8eafe66306d4f8a4c7397c411ddc9e3412140309ff44f5b91a04e004",
    "audit_wave.py":"217ac120cf73eb06e99174f601760f5e2162d56b836e6205493885b8fb45157b",
    "audit_wave_depth.py":"99f2e8b56d4f1757e62205e7f67b37f6834cab714e07058450fb25e4d362d361",
    "free_compare.py":"aac0d79a2a4dcba595741bbcb295e3806f78865d07a4df8001cfb584c9896325",
    "natural22.py":"d17cc3d53603d97d7525db689229026b8604763c5d073fdb11abc9395ef21955",
    "tw_wave.py":"fcaf7fbba419f260da74be47feea9468a4be8e55ffe910fa40b89101fd478231",
}
SCOPE = dict(original_gate_passed=False, ordered_replay_passed=False, formal=False,
             diagnostic_only=True, free_pair=False, performance_credit=False,
             state_checked=False, causal_attribution=False, admission_granted=False)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, pin=None):
    need(path.is_file() and not path.is_symlink(), "invalid evidence file")
    data = path.read_bytes()
    need(pin is None or sha256(data).hexdigest()==pin, "file identity mismatch")
    return data


def prepare(h, b, r):
    d = h.parent
    w, old = d/"tw38-oracle.PYEzbwtI", d/"tw19wd"
    need(h.name=="tw41-cache.7FXX4Eoi" and b==d.parent/B/"Bobs" and r==d.parent/R/"Aobs",
         "wrong S41 owner paths")
    read(h/"launch.sha256", LAUNCH)
    for folder,pins in ((h,PINS),(old,READERS)):
        for name,pin in pins.items():
            read(folder/name,pin)
    sys.path[:0] = list(map(str,(h,w,old,d/"tw22paper")))
    import observe41 as s
    import apc22 as apc
    import natural22 as nat
    for folder,pins in ((h,PINS),(old,READERS)):
        for name in pins:
            if name!="cache41_probe.py" and name!="cache41.py":
                need(Path(sys.modules[name[:-3]].__file__).resolve()==folder/name,"reader path")
    qa = s.base.q64.audit
    qa.check_list(h,h/"launch.sha256",full=False)
    for root in (b,r):
        owner = root.parent
        listed = h/(owner.name+".evidence")
        if root==r:
            read(listed,R_LIST)
        qa.closed(owner)
        qa.check_list(owner,listed,full=True)
    need(read(h/"tw41-c3b-exit").strip()==b"0" and read(h/"tw41-c3r-exit").strip()==b"1"
         and not read(h/"tw41-c3r-audit.json"), "unexpected original status")
    report = json.loads(read(h/"tw41-c3b-audit.json",B_AUDIT))
    api,_ = s.load(w)
    ctx,receipts = api.setup(w,w/"tw38-lv-proof.json",PROOF)
    candidate = api.observe(ctx,b.parent,"Bobs",receipts)
    arm = candidate[0][0]
    need(json.loads(json.dumps(arm["summary"]))==report["observed"]
         and report["owner"]==B and s.native.covered(candidate),
         "candidate receipt drift")
    ordered,launch,_ = api.view(ctx,b.parent,candidate,receipts)
    ordered.binding["cache_summary_sha256"] = sha256(json.dumps(
        report["cache_summary"],sort_keys=True,allow_nan=False).encode()).hexdigest()
    need(json.loads(json.dumps(ordered.binding))==json.loads(read(h/"tw41-c3r-plan.json"))["binding"],
         "R binding")
    return s,apc,nat,ordered,launch,arm


def ordered_arm(s,apc,nat,ctx,launch,root):
    # The frozen verifier must first reject exactly the APC field. The independent
    # reader then binds the actual SSE count, without changing the historical gate.
    view = NS(**dict(vars(apc.fc),case=apc.case))
    entry = NS(q64=s.base.q64,expected=launch)
    reader = s.private(apc.obs.arm,entry=entry,fc=view)
    audit = s.private(nat.ordered.audit,read_arm=reader,validate=nat.validation(ctx.keys))
    arm = audit(ctx,root.parent,"Aobs")
    info = arm["summary"]["admission"]
    need(info["verified_native_enqueues"]==34 and info["complete_single_wave"]
         and info["all_queued_in_dispatch_order"] and arm["dispatched"]==ctx.keys[2:],
         "R dispatch or enqueue mismatch")
    return arm


def pool(log):
    sizes = {int(x.replace(",","")) for x in re.findall(
        r"NPU KV cache size:\s+([0-9,]+) tokens", log)}
    need(len(sizes)==1 and min(sizes)>0, "missing or ambiguous KV size")
    return sizes.pop()


def metrics(ctx,apc,root,arm):
    counts = [x["cached"] for x in arm["rows"]]
    hits = sum(counts[2:])
    log = "\n".join(read(root/("server."+k)).decode(errors="replace") for k in ("stdout","stderr"))
    engine = ctx.cap.geometry(log,32*65536-hits)
    samples = list(map(json.loads,read(root/"capacity.jsonl").splitlines()))
    need(samples[0]["ns"]<=arm["release"] and samples[-1]["ns"]>=max(x["end"] for x in arm["rows"]),
         "pressure sampling interval")
    pressure = ctx.cap.pressure(samples)
    totals = apc.counters(arm["rows"],engine,pressure)
    need(sum(c for _,c,_,_ in arm["steps"])==totals["observed_context_rows"]
         and len(arm["steps"])==engine["steps"], "worker/context disagreement")
    prior = apc.donors(ctx.prompts,arm["layout"],counts)
    return dict(**totals,**prior,kv_capacity_tokens=pool(log),preemptions=pressure.get("preemptions"),
                excess_context_rows=engine["excess_context_rows"],
                recomputed_metric=pressure.get("recomputed_metric"),
                sampled_running_peak=pressure.get("running_peak_sampled"),
                sampled_waiting_peak=pressure.get("waiting_peak_sampled"),
                sampled_kv_peak=pressure.get("kv_peak_sampled"),owner=root.parent.name,
                steps_with_warmups=len(arm["layout"]),validated_http_positions=arm["summary"]["matched_http_tokens"])


def locate(left,right,names):
    first = next((i for i,(x,y) in enumerate(zip(left,right)) if x!=y),None)
    need(first is not None, "no localizable first layout divergence")
    def arrivals(layout):
        return list(dict.fromkeys(row[0] for frame in layout for row in frame))
    a,b = arrivals(left),arrivals(right)
    need(len(a)==len(b)==len(names)==34 and set(a)==set(b)==set(names),"request membership")
    one,two = left[first],right[first]
    slot = next((i for i,(x,y) in enumerate(zip(one,two)) if x!=y),min(len(one),len(two)))
    focus = two[slot][0] if slot<len(two) else one[slot][0]
    def side(layout,order):
        prefill = [dict(step=i,slot=j,start=start,rows=q)
                   for i,frame in enumerate(layout,1) for j,(k,start,q,_) in enumerate(frame)
                   if k==focus and start<65536]
        need(prefill, "missing focus prefill")
        return dict(width=len(layout[first]),measured_first_seen_rank=order.index(focus)-1,
                    first_step=prefill[0]["step"],prefill=prefill)
    return dict(same_worker_order=a==b,matching_first_seen_ranks=sum(k==v for k,v in zip(a[2:],b[2:])),
                identical_layout_steps_before_split=first,first_different_step=first+1,
                slot_zero_based=slot,request=names[focus],B=side(left,a),R=side(right,b))


def inspect(h,b,r):
    s,apc,nat,ctx,launch,left = prepare(h,b,r)
    right = ordered_arm(s,apc,nat,ctx,launch,r)
    need(all(x["request"]==y["request"] for x,y in zip(left["rows"],right["rows"]))
         and left["pid"]!=right["pid"] and left["release"]!=right["release"],"independent requests")
    names = {apc.obs.token_hash(p):k for p,k in zip(ctx.prompts,apc.KEYS)}
    cut = locate(left["layout"],right["layout"],names)
    x,y = metrics(ctx,apc,b,left),metrics(ctx,apc,r,right)
    need(not x["measured_cached"] and y["measured_cached"]>0,"not the rejected APC branch")
    admission = right["summary"]["admission"]
    return dict(**SCOPE,diagnosis_complete=True,original_R_audit_exit=1,original_failure="raw response or APC",
                source_sha256=sha256(read(Path(__file__))).hexdigest(),B_audit_sha256=B_AUDIT,
                R_evidence_sha256=R_LIST,admission=admission,layout=cut,B=x,R=y,
                R_queued_as_B_first_seen=True,B_core_enqueue_recorded=False,
                hit_at_first_split=cut["request"] in y["hits"] and
                   y["hits"][cut["request"]]["first_step"]==cut["first_different_step"],
                kv_capacity_delta_R_minus_B=y["kv_capacity_tokens"]-x["kv_capacity_tokens"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("helper","candidate","replay"):
        parser.add_argument(name,type=Path)
    opt = parser.parse_args()
    try:
        paths = (opt.helper,opt.candidate,opt.replay)
        need(all(p.absolute()==p.resolve(strict=True) for p in paths),"noncanonical directory")
        doc = inspect(*(p.resolve(strict=True) for p in paths))
    except Exception as exc:
        # Never export a traceback containing wire, sampler or raw API data.
        frames = []
        trace = exc.__traceback__
        while trace:
            frames.append([Path(trace.tb_frame.f_code.co_filename).name,trace.tb_lineno])
            trace = trace.tb_next
        print(json.dumps(dict(**SCOPE,diagnosis_complete=False,error=type(exc).__name__,frames=frames)))
        return 1
    print(json.dumps(doc,sort_keys=True,allow_nan=False))
    return 2


if __name__=="__main__":
    raise SystemExit(main())
