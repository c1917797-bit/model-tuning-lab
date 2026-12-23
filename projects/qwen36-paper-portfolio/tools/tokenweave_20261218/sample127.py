"""S127 four sealed Q32 observations. Read-only and without NPU libraries.

Rebuild all committed events and request-20 score observations; compare every
active target cache write digest at the same logical coordinates. A60 remains
the original comparison. Neither A69 nor the R72 capacity control replaces it.
"""
from collections import Counter, namedtuple
import json
from math import isfinite
from pathlib import Path
import re
import sys

import depth62
import tail127 as tail
from tail127 import base, tokens, sha, Q, row


STAGE="tw127-active.9L294e92"
AUDIT="cf0c9e8e8c2f30674c2bd37de57e4f63469bb34a264c43c3bb7f1400c0ec8547"
SEALED={
    "A60":("tw60-state.9idZHFgG/Aobs.json",base.A_REPORT),
    "A69":("tw69-fia.vaTsC2S9/Aobs.json","5c54ff64717cbfa0db9e3bfcb5e187957f7fe10ab95dc33b912847257e05c88d"),
    "R72":("tw72-check.KfPX3HKt/R.json","3409d34aad057e5767097ec64cda66cc2c37979164ae7c51e99618026f71ad76"),
}
Event=namedtuple("Event","step slot offset width rows mixed role draft accepted start length")
Sample=namedtuple("Sample","hidden logits top choice role prefix draft fp32 flat step dtype width input_last")
Point=namedtuple("Point","logical mapping states mode")
FIELDS=("hidden","logits","top","choice","role","prefix","draft")
PAIRS=(("A60","B127"),("A69","B127"),("R72","B127"),
       ("A69","R72"),("A60","A69"),("A60","R72"))


def need(ok,key):
    if not ok:
        raise ValueError("sample127 "+key)


def focus_rows(frame,ids,key,last,start,evs):
    p=frame["trace26"]
    j=p["slot"]
    prompt,off,q,count=frame["rows"][j]
    result=frame["results"][j]
    need(key==p["prompt"]==prompt and (p["previous"],p["input_start"],p["q"],p["end"])==
         (start,off,q,Q+start) and p["prefix"]==tokens(ids[:start]) and
         p["input_last"]==tokens([ids[start-1] if start else last])
         and p["draft"]==result[4] and
         len(p["scores"])==len(evs)==min(result[0],512-start)>0,"request-20 cursor")
    flat=j+sum(v[3] for v in frame["rows"][:j])
    out=[]
    for z,(raw,ev) in enumerate(zip(p["scores"],evs)):
        hidden,logits=raw["hidden"],raw["logits"]
        need((ev.step,ev.slot,ev.start,ev.length)==(frame["step"],j,off,q)
             and raw["flat"]==flat+z and hidden["width"]==5120 and
             hidden["dtype"]=="torch.bfloat16" and logits["width"]>=2 and
             logits["dtype"] in ("torch.bfloat16","torch.float32") and
             all(base.pin(x) for x in (hidden["sha256"],logits["sha256"],raw["fp32"]))
             and (logits["dtype"]!="torch.float32" or raw["fp32"]==logits["sha256"]),
             "sample ABI")
        (first,x),(second,y)=raw["top"]
        need(first!=second and base.pin(first) and base.pin(second) and
             isfinite(x) and isfinite(y) and x>=y,"score top two")
        witness=frame["witness26"]
        if not z and witness is not None:
            need(witness["raw"]["sha256"]==raw["fp32"] and witness["index"]==flat,
                 "witness score")
        out.append(Sample(hidden["sha256"],logits["sha256"],raw["top"],tokens([ids[start+z]]),
                          ev.role,p["prefix"],p["draft"],raw["fp32"],flat+z,ev.step,
                          logits["dtype"],logits["width"],p["input_last"]))
    return out


def events(frames,run,outputs,last):
    names=run["names"]
    ids={names[k]:[x for chunk in parts for x in chunk] for k,parts in outputs.items()}
    tab={name:[] for name in ids}
    progress={name:0 if name=="warmup-00" else 16128 for name in ids}
    focus=[]
    for i,frame in enumerate(frames):
        rows=frame["rows"]
        total=sum(v[2] for v in rows)
        mixed=any(v[1]<Q for v in rows) and any(v[1]>=Q for v in rows)
        seen=False
        pos=0
        for j,((key,p,q,k),result) in enumerate(zip(rows,frame["results"])):
            name=names[key]
            start=len(tab[name])
            offset=pos
            pos+=q
            if p<Q:
                need(not start and p==progress[name] and p+q<=Q and not k,"prefill cursor")
                progress[name]+=q
                if p+q<Q:
                    continue
            else:
                need(progress[name]==Q and 0<start<512 and p==Q+start-1,"decode cursor")
            n,accepted,_,_,draft=result
            take=min(n,512-start)
            evs=[]
            for z in range(take):
                role=("prefill" if p<Q else "direct" if not k else "bonus" if z
                      else "accepted" if accepted else "rejected")
                evs.append(Event(i+1,j,offset,len(rows),total,mixed,role,
                                 None if z else draft,None if z else accepted,p,q))
            if name=="request-20":
                need(frame["trace26"] is not None,"missing selected sample")
                focus.extend(focus_rows(frame,ids[name],key,last,start,evs))
                seen=True
            tab[name].extend(evs)
        need((frame["trace26"] is not None)==seen,"extraneous sample")
    need(len(focus)==512 and len({(x.dtype,x.width) for x in focus})==1 and
         len(ids)==len(tab)==34 and all(len(e)==len(ids[k])==512 for k,e in tab.items()),
         "committed position coverage")
    return ids,tab,focus


def point(raw,step,frame):
    widths=[q if p>=Q else 1 for _,p,q,_ in frame]
    seq=raw["sequence"]
    slots=[s for line,_ in seq for s in line]
    mode=raw["mode"]
    layout=sha(json.dumps([v[:3] for v in frame],separators=(",",":")).encode())
    need(raw["step"]==step and raw["layout"]==layout and
         (mode,raw["replay"]) in (("FULL",1),("NONE",0)) and
         raw["channels"]==2560 and raw["page"] in (64,128,256,512,896)
         and [len(v) for v,_ in seq]==widths and len(slots)==len(set(slots)) and min(slots)>0
         and all(d in (0,1,2) and (d or len(z)==1) for z,d in seq)
         and base.pin(raw["slots"]),"cache geometry")
    groups=raw["metadata_groups"]
    types={}
    need(len(groups)==64 and all(type(g) is int and 0<=g<=len(types)
         and types.setdefault(g,i%4==3)==(i%4==3) for i,g in enumerate(groups)),"metadata groups")
    n=sum(v[2] for v in frame)
    counts=dict(ssm=len(slots),conv=len(slots)+2*len(frame),k=n,v=n)
    states=raw["states"]
    need(len(states)==128 and all((i,k)==field and size==row.SIZE[k]*counts[k]
         and base.pin(h) for (i,k,size,h),field in zip(states,row.LAYERS))
         and raw["active_bytes"]==sum(s[2] for s in states),"cache ABI or coverage")
    logical=(layout,mode,raw["replay"],raw["page"],raw["channels"],raw["active_bytes"],
             tuple(groups),tuple((len(v),d) for v,d in seq))
    return Point(logical,raw["slots"],tuple(v[3] for v in states),mode)


def source(stage,doc,name):
    candidate=name=="B127"
    if candidate:
        info=doc
        root=stage.parent.parent/info["owner"]/"Bobs"
        manifest=stage/"evidence"
        need(re.fullmatch(r"tw127-ragged\.[a-zA-Z0-9]{8}",info["owner"]) and
             doc["source_pair"]==[tail.NATIVE,info["cache"]["source"]] and
             not doc["formal"] and not doc["numerical_gate_passed"],"B identity")
    else:
        owner,path,seal,cache0,_=base.ARMS[name]
        root=stage.parent.parent/owner
        file,pin=SEALED[name]
        report=json.loads(base.read(stage.parent/file,pin))
        info=report["observations"] if name=="R72" else report
        manifest=stage.parent/path
        need(info["owner"]==root.parent.name and (seal is None or info["inventory"]==seal)
             and info["cache"]["trace_sha256"]["rank-0.jsonl"]==cache0,"sealed native")
    files=base.inventory(base.read(manifest,info["inventory"]))
    def fetch(relative):
        key=root.name+"/"+relative
        return base.read(root/relative,files[key])
    need(base.read(root.parent/"exit_code",files["exit_code"]).strip()==b"0","owner exit")
    src=sha(fetch("site/tw_observe.py"))
    summary=info["cache"]
    need(summary["source"]==src and summary["owner"]==root.parent.name and
         summary["candidate"] is candidate and summary["ranks"]==4 and
         summary["steps"]==849,"cache summary")
    names,out=tail.client(fetch)
    prompt=json.loads(fetch("client/request-20/request.json"))["prompt"]
    need(names[tokens(prompt)]=="request-20","target identity")
    ranks,pids,scans=[],[],[]
    for rank in range(4):
        key=f"rank-{rank}.jsonl"
        need(summary["trace_sha256"][key]==files[root.name+"/q38_cache41/"+key],"cache pin")
        hd,*cache=fetch("q38_cache41/"+key).splitlines()
        head=json.loads(hd)
        sample,*traces=fetch(f"q38_observe/sample-{rank}.jsonl").splitlines()
        pid=head["pid"]
        expected=dict(rank=rank,logical=rank,physical=rank+2,length=Q,pid=pid,source=src)
        need(type(pid) is int and pid>0 and json.loads(sample)==expected and
             head==dict(expected,candidate=candidate,schema=41) and
             len(cache)==len(traces)==849,"worker")
        pids.append(pid)
        if rank==0:
            frames=[json.loads(line) for line in traces]
            run=tail.sampler(frames,names,out)
            ids,tab,focus=events(frames,run,out,prompt[-1])
        scan=depth62._Scan()
        prior={}
        points=[]
        for i,(line,frame) in enumerate(zip(cache,frames),1):
            if rank:
                sample=json.loads(traces[i-1])
                need(sample["step"]==i and sample["rank"]==rank and
                     sample["rows"]==frame["rows"] and sample["results"] is None
                     and sample["trace26"] is None,"TP sample binding")
            raw=json.loads(line)
            rec=point(raw,i,frame["rows"])
            need(not rank or rec.logical==ranks[0][i-1].logical,"rank logical metadata")
            points.append(rec)
            for j,(r,result,seq) in enumerate(zip(frame["rows"],frame["results"],raw["sequence"])):
                key,p,q,_=r
                scan.add(i,j,r,result,prior.get(key),seq)
                if p+q>=Q:
                    prior[key]=(i,result[0])
        ranks.append(points)
        scans.append(scan.report(rank))
    depth62._workers(fetch("server.stdout"),pids)
    depth={k:sum(s[k] for s in scans) for k in ("prior_mismatches","explained_resets","unexplained")}
    need(depth["prior_mismatches"]==depth["explained_resets"] and not depth["unexplained"]
         and summary["prior_depth_exact"] is (depth["prior_mismatches"]==0),"depth accounting")
    return dict(ids=ids,events=tab,focus=focus,ranks=ranks,depth=depth,source=src,
                layout=run["layout"],emissions=run["outputs"])


def sampled(a,b):
    need(len(a)==len(b)==512,"focus count")
    result={}
    for k in Sample._fields:
        changed=[i for i,(l,r) in enumerate(zip(a,b),1) if getattr(l,k)!=getattr(r,k)]
        result[k]=dict(count=len(changed),first=changed[0] if changed else None,
                       last=changed[-1] if changed else None)
    return result


def emitted(a,b,warm):
    keys=sorted(k for k in a["ids"] if k.startswith("warmup-" if warm else "request-"))
    need(len(keys)==(2 if warm else 32),"case count")
    exact=matched=0
    fields=Counter()
    for k in keys:
        left,right=a["ids"][k],b["ids"][k]
        x,y=a["events"][k],b["events"][k]
        need(len(left)==len(right)==len(x)==len(y)==512,"token count")
        exact+=int(left==right)
        matched+=sum(l==r for l,r in zip(left,right))
        for l,r in zip(x,y):
            for f in Event._fields:
                fields[f]+=int(getattr(l,f)!=getattr(r,f))
    return dict(requests=len(keys),positions=len(keys)*512,exact_requests=exact,
                matched_tokens=matched,event_field_differences=fields)


def state(a,b):
    checked=Counter()
    changes=Counter()
    modes=Counter()
    steps=Counter()
    maps=0
    first=None
    need(len(a)==len(b)==4 and all(len(x)==849 for x in a+b),"TP step coverage")
    for step in range(1,850):
        for rank in range(4):
            x,y=a[rank][step-1],b[rank][step-1]
            need(x.logical==y.logical and len(x.states)==len(y.states)==len(row.LAYERS),
                 "unpaired logical state")
            maps+=int(x.mapping!=y.mapping)
            for (layer,kind),p,q in zip(row.LAYERS,x.states,y.states):
                checked[kind]+=1
                if p!=q:
                    changes[kind]+=1
                    modes[x.mode]+=1
                    steps[step]+=1
                    if first is None or (step,layer)<(first["step"],first["layer"]):
                        first=dict(step=step,layer=layer,mode=x.mode,fields={})
                    if (step,layer)==(first["step"],first["layer"]):
                        first["fields"].setdefault(kind,[]).append(rank)
    return dict(checked=sum(checked.values()),checked_by_field=checked,
                changed=sum(changes.values()),changed_by_field={k:changes[k] for k in checked},
                changed_by_mode=modes,changed_by_step=steps,first=first,
                different_physical_mapping_rank_steps=maps)


def compare(a,b):
    need(a["layout"]==b["layout"] and len(a["layout"])==849,"unpaired event layout")
    result=dict(steps=849,layout_aligned=True,observer_equal=a["source"]==b["source"],
                warmup=emitted(a,b,True),measured=emitted(a,b,False),
                request20=sampled(a["focus"],b["focus"]))
    # Reject an incomparable prefix before considering later cache receipts.
    need(a["emissions"]==b["emissions"] and all(z["positions"]==z["matched_tokens"]
         and not any(z["event_field_differences"].values())
         for z in (result["warmup"],result["measured"])),"event or token mismatch")
    result["cache"]=state(a["ranks"],b["ranks"])
    return result


def review(stage,pin):
    need(stage.is_absolute() and stage.resolve(strict=True)==stage and stage.name==STAGE
         and pin==AUDIT,"S127 audit identity")
    doc=json.loads(base.read(stage/"audit.json",pin))
    arms={name:source(stage,doc,name) for name in (*SEALED,"B127")}
    need(arms["A60"]["source"]==tail.NATIVE and
         arms["A69"]["source"]==arms["R72"]["source"]!=arms["B127"]["source"],
         "observer identity")
    pairs={x+"_"+y:compare(arms[x],arms[y]) for x,y in PAIRS}
    raw=pairs["A60_B127"]
    need(doc["diagnostic_exit"]==2 and all(raw["cache"]["changed_by_field"][k]==
         doc["raw_comparison"]["differences"].get(k,0) for k in row.SIZE)
         and all(doc["focus"][k]=={j:raw["request20"][k][j] for j in ("first","count")}
                 for k in FIELDS),"original A60 verdict")
    native=pairs["A69_R72"]
    need(not native["cache"]["changed"] and
         not any(native["request20"][k]["count"] for k in FIELDS),"native controls")
    result=dict(pairs=pairs,depth={k:v["depth"] for k,v in arms.items()},
                original_A60_exit=2,rank_count=4,request20_positions=512,
                scope="A60 preserved. A69 native diagnostic. R72 native capacity control. "
                      "Post-write target cache only. Hidden states and logits only for request-20. "
                      "One-based steps and emitted positions. Zero-based ranks and layers.",
                numerical_gate_passed=False,formal=False,timing_authorized=False,
                graph_internals=False,draft_model_state=False,causal_attribution=False)
    need(not re.search("[0-9a-f]{64}",json.dumps(result,allow_nan=False)),"private hash")
    return result


if __name__=="__main__":
    stage,digest=sys.argv[1:]
    print(json.dumps(review(Path(stage),digest),sort_keys=True,allow_nan=False))
