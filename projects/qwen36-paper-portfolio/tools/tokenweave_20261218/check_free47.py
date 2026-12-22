"""Read the closed S42 diagnostic only, from a new directory sibling of N.

ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH="$N:$D/tw19wd:$D/tw22paper" \
  python3 -B check_free47.py --helpers "$D/pressure02"

0 = all observed fields aligned, 2 = observed difference, 1 = incomplete proof.
No formal credit. The client differs from the original timing protocol.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

N = "tw42-free.HZhvNSCt"
LAUNCH = "1b54de809382e63cd12907c897ba3fb92443e02631a8869c4574e7cd49f6b90e"
OWNERS = {"Aobs":"tw42-f1a.y6P5RMYn", "Bobs":"tw42-f1b.NBWpgswJ"}
READERS = {"free42.py":"85bf2c970c804fea4e3e4cbbff4b9f818d16ef19b8b8e5e38ffc578419f3e77f",
           "ingress41.py":"9b7f741ffd8f73bf983288d7682c0812ca44429b0c9a414d0071fd017e966dde",
           "q32native27.py":"d057a68b9c16357187b97ca940529c9289d08078e6446f52f122282223d2a482",
           "geometry27.py":"631573df08b537d53b87494426f68ad352d154b4b3319d41ecb8c2fe9d0fd3a1"}
SCOPE = dict(formal=False,formal_pairs=0,numerical_gate_passed=False,diagnostic_only=True,
             full_state_credit=False,performance_credit=False,causal_attribution=False,
             hidden_logits_scope="request-20 committed positions on rank 0",
             unselected_bonus_checked=False,cache_state_checked=False,
             core_enqueue_order_recorded=False,original_timing_protocol=False)


def need(ok,message):
    if not ok:
        raise ValueError(message)


def raw(path):
    need(path.is_file() and not path.is_symlink(),"missing or linked evidence file")
    return path.read_bytes()


def file_sha(path):
    return sha256(raw(path)).hexdigest()


def terminal(n):
    # Check before importing the service helpers or opening live owner data.
    status = raw(n/"relay42"/"exit").strip()
    need(status in (b"0",b"2"),"S42 did not close normally")
    for role,owner in OWNERS.items():
        tag = owner.split(".")[0]
        need(raw(n/(tag+"-exit")).strip()==(status if role=="Bobs" else b"0")
             and raw(n.parent.parent/owner/"exit_code").strip()==b"0"
             and json.loads(raw(n/("free42-"+role+".start")))["owner"]==owner,
             "wrong or incomplete MAIN arm")
    return int(status)


def reopen(helpers):
    d = helpers.parent
    n,old = d/N,d/"tw19wd"
    need(helpers.name=="pressure02" and helpers.absolute()==helpers.resolve(strict=True)
         and n==n.resolve(strict=True) and old==old.resolve(strict=True),"helper scope")
    status = terminal(n)
    need(file_sha(n/"launch.sha256")==LAUNCH,"launch pin")
    paths = {k:(n if k in ("free42.py","ingress41.py") else old)/k for k in READERS}
    need(all(file_sha(p)==READERS[k] for k,p in paths.items()),"reader drift")
    import free42 as f
    import geometry27 as g
    import q32native27 as q
    need(all(Path(sys.modules[p.stem].__file__).resolve()==p for p in paths.values())
         and f.q is g.free is q.free,"unexpected reader origin")
    f.check_list(n,n/"launch.sha256",full=False)
    ctx = f.setup(helpers,"Bobs")
    views = {}
    def capture(context,owner,role):
        need(role not in views and owner==d.parent/OWNERS[role],"owner binding")
        view = f.observed(context,owner,role)
        views[role] = view
        return view
    # Invoke exactly the recheck branch. Preserve its checks of the A/B seal
    # chain and retain only the transient, already validated arm objects.
    result = f.private(f.finalize,observed=capture)(helpers,ctx,"Bobs")
    a,b = views["Aobs"],views["Bobs"]
    need(result["report"]["audit_exit"]==status and result["report"]["formal"] is False,
         "S42 terminal verdict")
    pins = dict(READERS,launch=LAUNCH,reader=file_sha(Path(__file__)))
    for role,owner in OWNERS.items():
        rc = owner.split(".")[0]
        report = result if role=="Bobs" else dict(seal=f.digest(f.path(role,"seal")),report=f.verdict(a))
        path = n/(rc+"-audit.json")
        need(raw(path)==f.encoded(report),"original relay output drift")
        if role=="Aobs":
            need(f.seal(role)["control"] is None,"unexpected A control")
        for p in (path,f.path(role,"seal"),f.path(role,"evidence")):
            pins[p.name]=file_sha(p)
    need(terminal(n)==status,"changed relay")
    return f,g,q,a,b,ctx,result["report"],pins


def first_layout(arms,names,at):
    if at is None:
        return None
    x,y = [a["layout"][at-1] if at<=len(a["layout"]) else [] for a in arms]
    j = next((i for i,(l,r) in enumerate(zip(x,y)) if l!=r),min(len(x),len(y)))
    def side(frame):
        row = None
        if j<len(frame):
            key,start,width,drafts = frame[j]
            row = dict(request=names[key],start=start,q=width,drafts=drafts,
                       offset=sum(x[2] for x in frame[:j]))
        return dict(width=len(frame),total_rows=sum(x[2] for x in frame),row=row)
    return dict(step=at,slot=j,A=side(x),B=side(y),
                same_members={v[0] for v in x}=={v[0] for v in y},
                same_member_order=[v[0] for v in x]==[v[0] for v in y])


def first_events(f,left,right):
    """Align by request and committed position. Keep the two original clocks."""
    fields = (*f.FIELDS,"output")
    first = dict.fromkeys(fields)
    earliest = {}
    for i,key in enumerate(f.KEYS):
        for j,(u,v) in enumerate(zip(left["events"][i],right["events"][i])):
            order = (min(u.step,v.step),max(u.step,v.step),min(u.slot,v.slot),j,i)
            for k in fields:
                changed = (left["rows"][i]["ids"][j]!=right["rows"][i]["ids"][j]
                           if k=="output" else getattr(u,k)!=getattr(v,k))
                if changed and (k not in earliest or order<earliest[k]):
                    earliest[k]=order
                    first[k]=dict(request=key,position=j+1,steps=[u.step,v.step],
                                  slots=[u.slot,v.slot],roles=[u.role,v.role])
    return first


def coordinates(g,view,position):
    # Whitelist geometry. geometry27.at also returns raw scores, which stay local.
    data = g.at(view.arm,view.focus,position)
    frame = view.arm["layout"][data["step"]-1]
    result = {k:data[k] for k in ("step","slot","width","total","role",
                  "absolute_input_position","physical_query_row","compressed_score_row")}
    result["same_13_request_shape"] = (len(frame)==13 and all(r[1]>=32768 for r in frame)
                                         and [r[2:] for r in frame]==[[2,1]]*12+[[1,0]])
    return result


def summarize(f,g,q,a,b,prompts,prior,report):
    need(f.encoded(report)==f.encoded(f.verdict(a,b)),"reviewed report changed")
    left,right = a.arm,b.arm
    names = {f.OBS.token_hash(p):key for p,key in zip(prompts,f.KEYS)}
    need(len(names)==34 and f.KEYS[q.I]=="request-20","prompt mapping")
    point = f.OBS.token_hash(prompts[q.I])
    cut = report["comparison"]
    sides = {}
    blocks = []
    for role,v in (("Aobs",a),("Bobs",b)):
        arm = v.arm
        cached = [row["cached"] for row in arm["rows"]]
        need(cached==[0]+[16128]*33,"unexpected APC distribution")
        context = sum(step[1] for step in arm["steps"])
        need(context==32*(32768-16128),"recomputed or missing prefill")
        front = g.blocks(arm,point)
        blocks.append(front["blocks"])
        seen = list(dict.fromkeys(names[x[0]] for frame in arm["layout"] for x in frame))
        need(seen==f.KEYS[:2]+v.info["first_seen_worker"],"worker order")
        sides[role]=dict(owner=arm["summary"]["owner"],measured_steps=len(arm["steps"]),
                      frames_per_rank=v.info["frames_per_rank"],mixed_steps=v.info["mixed_steps"],
                      http_sockets=v.info["network"]["sockets"],
                      cached_warmup=cached[:2],cached_per_measured_request=16128,
                      measured_context_rows=context,focus_first_seen=front["first_seen_measured_1based"])
    old = q.comparison(left,right,a.focus,b.focus)
    need(old["scan"]==cut["request20"] and old["scan"]["batch_layout_first"]==
         cut["first_layout_step_difference"],"inconsistent original scan")
    first = first_events(f,left,right)
    for k in f.FIELDS:
        need((first[k] is None)==(cut["events"]["warm_matches"][k]+
              cut["events"]["measured_matches"][k]==17408),"event accounting")
    need((first["output"] is None)==(cut["matched_outputs"]==17408),"HTTP accounting")
    extra = old["gates"]
    fields = old["first_fields"]
    positions = sorted({1,280,506,507,512,*(i for i in fields.values() if i)})
    locations = [dict(position=i,comparable=i<=old["scan"]["comparable_rows"],
                      A=coordinates(g,a,i),B=coordinates(g,b,i)) for i in positions]
    shape = g.intervals(*blocks)
    coverage = b.info["coverage"]
    proof = {k:prior[k] for k in ("owner","verified_steps","same_input_checks",
            "actual_input_checks","verified_direct","verification_only","prior_free_measured_exact")}
    need(proof["verification_only"] is True and proof["owner"]==coverage["prior_owner"]
         and proof["verified_direct"]==13440 and proof["verified_steps"]==68 and
         proof["actual_input_checks"]==proof["same_input_checks"]==51408,"prior identity")
    current = {k:coverage[k] for k in ("direct_calls","unverified_shape_layers",
                                        "observed_projection_steps_per_rank","prior_complete")}
    current["missing_row_heights"] = len(coverage["missing"])
    ok = report["audit_exit"]==0 and all(extra.values())
    counts = {k:cut[k] for k in ("matched_outputs","matched_warmup","matched_measured",
                "warm_exact","measured_exact","first_worker_rank_difference","events",
                "first_output_differences","worker_order")}
    return dict(**SCOPE,complete=True,original_exit=report["audit_exit"],diagnostic_exit=0 if ok else 2,
                original_gates=cut["gates"],additional_gates=extra,arms=sides,alignment=counts,
                first_by_field=first,first_layout=first_layout((left,right),names,
                    cut["first_layout_step_difference"]),prior_verification=proof,live_coverage=current,
                focus=dict(request=f.KEYS[q.I],committed=512,scan=old["scan"],
                           first_fields=fields,prefill=shape,positions=locations),
                indexing="step and committed position from one, slots and physical rows from zero")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helpers",required=True,type=Path)
    opt = parser.parse_args()
    try:
        f,g,q,a,b,ctx,report,pins = reopen(opt.helpers)
        doc = summarize(f,g,q,a,b,ctx.prompts,ctx.prior,report)
        text = json.dumps(doc,sort_keys=True,allow_nan=False)
        need(not re.search("[0-9a-f]{64}",text),"unexpected private fingerprint")
        doc["file_sha256"]=pins
        print(json.dumps(doc,sort_keys=True,allow_nan=False))
        return doc["diagnostic_exit"]
    except Exception as exc:
        frames = []
        trace = exc.__traceback__
        while trace:
            frames.append([Path(trace.tb_frame.f_code.co_filename).name,trace.tb_lineno])
            trace = trace.tb_next
        print(json.dumps(dict(**SCOPE,complete=False,error=type(exc).__name__,frames=frames)))
        return 1


if __name__=="__main__":
    raise SystemExit(main())
