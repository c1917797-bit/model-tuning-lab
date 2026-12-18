"""Audit full, cold, hot, split comparisons by actual request IDs, positions and rank."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import re
import sys
from compare_long import protocol, test
from stage_aligned import sources
from stage_cohort import observer, extract
from stage_release import release_sources


def read(f):
    return json.loads(f.read_bytes())


def rows(f):
    return [json.loads(x) for x in f.read_bytes().splitlines()]


def key(rid):
    return sha256(rid.encode()).hexdigest()


def match(rid, base):
    return re.fullmatch(re.escape(base)+r"-0(?:-[0-9a-fA-F]{8})?",rid)


def diff(x,y):
    if x==y:
        return None
    return next((i for i,(l,r) in enumerate(zip(x,y),1) if l!=r),1+min(len(x),len(y)))


def scan(p, free=None):
    la=read(p/"launch.json")
    arm=la["arm"]
    test((p/"exit_code").read_text().strip()=="0" and (p/"cases/complete").exists()
         and read(p/"cleanup.json")==dict(pid=read(p/"pid.json")["pid"],server_exit=0),"service exit")
    base=Path(__file__).resolve().parent
    aligned="--enable-hypic-aligned" in la["cmd"]
    staged=arm=="A" and (p/"observe/admission.jsonl").exists()
    release=la["wheel"]=="d3019a88ed575f2c5eac32e9f2262346a31cdfe4b89bf5fe8dfd5eb74f669df6"
    scripts=release_sources(base) if release else (sources(base) if aligned else {})
    if free is not None:
        test(not staged and not (p/"observe/release.jsonl").exists(),"order replay not allowed")
        scripts=free["scripts"]
    if staged:
        scripts["compare_trace.py"]=observer(base)
    for k,file in (("observer","compare_trace.py"),("client","compare_long.py"),("launcher","hypic_auto_service.py")):
        src=scripts.get(file,(base/file).read_text())
        test(la[k]==sha256(src.encode()).hexdigest(),"unrecognized "+k)
    if free is not None:
        test(arm in ("A","B") and la["wheel"]==(free["wheel"] if arm=="B" else None),"wheel identity")
        test(("hypic_prefix" in la["plugin_list"].split(","))==(arm=="B"),"wrong general plugin")
    else:
        test((arm=="A" and la["wheel"] is None and "hypic_prefix" not in la["plugin_list"]) or
             (arm=="B" and la["wheel"]==("d3019a88ed575f2c5eac32e9f2262346a31cdfe4b89bf5fe8dfd5eb74f669df6" if release and aligned else
                                         "e14db8e40538452ac4c02959fb24bd0454bdfd73bf998d5d6edd1a2c4b0f89f1" if aligned
                                         else "8d9631017829be91d6e9f07a1c4b5301cfec56786a0bb743eab0a27e35032c93")), "unexpected wheel")
    la["staged"]=staged
    la["release"]=release
    prompts={r["index"]:r["prompt"] for r in protocol()}
    cfg=read(p/"observe/target.json")
    test(len(cfg)==8 and all(cfg[sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()]==q
         for q,ids in prompts.items()),"prompt binding")
    sched=rows(p/"prefix/scheduler.jsonl") if arm=="B" else []
    result={}
    expected=[(k,30) for k in (("full","cold","hot") if arm=="B" else ("split",))]
    if aligned:
        expected.remove(("full",30))
    expected.extend(("wave",q) for q in prompts)
    if aligned and not release:
        expected.extend((k,q) for q in prompts if q!=30 for k in ("ref","pair"))
    if free is not None:
        expected=[("cold",30),("hot",30)] if arm=="B" else [("split",30)]
        expected.extend((phase,q) for phase in free["phases"] for q in prompts)
    test(len(sched)==(len(expected) if arm=="B" else 0),"unexpected scheduler entry")
    for phase,q in expected:
        name=f"{phase}-{q}"
        raw=read(p/"cases"/(name+".request"))
        if phase in ("full","ref","native","control"):
            test(raw.pop("cache_salt")=="hypic-diagnostic-bypass","unexpected salt")
        test(raw==dict(model="qwen38-27b",prompt=prompts[q],max_tokens=1024,seed=0,temperature=0,
                 stream=False,ignore_eos=False,return_token_ids=True),"unmatched prompt or sampling")
        data=read(p/"cases"/(name+".body"))
        output,=data["choices"]
        ids=output["token_ids"]
        finish=output["finish_reason"]
        test(data["usage"]["prompt_tokens"]==32768 and len(ids)==data["usage"]["completion_tokens"]
             and 0<len(ids)<=1024 and all(type(t) is int and t>=0 for t in ids) and
             (finish=="stop" or (finish=="length" and len(ids)==1024)),"response failed")
        if arm=="B":
            event,=[s for s in sched if match(s["request_id"],data["id"])]
            mode="native" if phase in ("full","ref","native","control") else ("cold" if phase=="cold" else "hot")
            test(mode==event["mode"] and event["num_computed_tokens"]==(16384 if mode=="hot" else 0)
                 and event["prefix_tokens"]==(0 if mode=="native" else 16384),"scheduler route "+name)
            token=key(event["request_id"])
        else:
            token=None
        result[name]=dict(q=q,id=data["id"],rid=token,ids=ids,finish=finish,states=[],steps=[],top={})
    test(len({x["id"] for x in result.values()})==len(expected),"duplicate HTTP ID")
    # A has no HYPIC receipt. Bind its rows using the unique prompt per phase, and
    # the separate first serial target by first appearance. Reject ambiguous maps.
    rank0=None
    for rank in range(4):
        events=rows(p/f"observe/events-{rank}.jsonl")
        test(events and all(x["rank"]==rank and x["event"]!="diagnostic_error" for x in events),"rank diagnostics")
        traces=[r for r in events if r["event"]=="sample"]
        order={}
        geometry=[]
        for i,event in enumerate(traces,1):
            test(i==event["seq"],"sequence gap")
            batch=[(r["q"],r["slot"],r["start"],r["n"]) for r in event["rows"]]
            test([e[1] for e in batch]==list(range(len(batch))),"missing rows")
            geometry.append(batch)
            for rec in event["rows"]:
                t=rec["id"]
                if t not in order:
                    if arm=="B":
                        name,=[k for k,v in result.items() if v["rid"]==t]
                    else:
                        name="split-30" if not order else "wave-"+str(rec["q"])
                        if free is not None and order:
                            wave=free["phases"][(len(order)-1)//len(prompts)]
                            name=wave+"-"+str(rec["q"])
                    test(name not in order.values() and result[name]["q"]==rec["q"],"trace assignment")
                    if rank==0:
                        result[name]["rid"]=t
                    test(result[name]["rid"]==t,"different rank request")
                    order[t]=name
                obj=result[order[t]]
                if rank==0:
                    obj["steps"].append((rec["pos"],batch,rec["slot"]))
                    if "sha" in rec:
                        pos=rec["pos"]
                        test(pos not in obj["top"] and 1<=pos<=len(obj["ids"]) and
                             rec["picked"]==[obj["ids"][pos-1]],"HTTP sampled token binding")
                        obj["top"][pos]=(rec["sha"],rec["top"],rec["scores"])
        test(len(order)==len(expected),"missing trace")
        if rank==0:
            rank0=geometry
        test(rank0==geometry,"rank schedule disagreement")
        reads=Counter()
        for e in events:
            if e["event"]=="bytes":
                test(e["checked"]==128 and e["n"]==16384,"readback")
                reads[order[e["id"]]]+=1
            if e["event"]=="prefill":
                obj=result[order[e["id"]]]
                test(len(e["hashes"])==128,"state coverage")
                obj["states"].append((rank,e["start"]+e["n"],e["hashes"]))
        if arm=="B":
            test(reads==Counter(k for k in result if k.startswith(
                ("hot-","wave-","pair-","first-","second-"))),"incomplete byte readback")
    for name,obj in result.items():
        valid=[x[0] for x in obj["steps"] if x[0]>0]
        test(valid[:len(obj["ids"])]==list(range(1,len(obj["ids"])+1)), "incomplete decode "+name)
        test(len(obj["top"])==min(5,len(obj["ids"])),"first five logits")
        if obj["q"]==30:
            test(sum(end==32768 for rank,end,h in obj["states"])==4,"missing post-prefill state")
    return result,la


def compare(x,y):
    first=diff(x["ids"],y["ids"])
    state={}
    for end in (16384,32768):
        lx={(rank,k):h for rank,at,d in x["states"] if at==end for k,h in d.items()}
        ly={(rank,k):h for rank,at,d in y["states"] if at==end for k,h in d.items()}
        if lx and ly:
            test(len(lx)==512 and lx.keys()==ly.keys(),"incompatible boundaries")
            changed=[k for rank,k in lx if lx[rank,k]!=ly[rank,k]]
            state[end]=dict(changed=len(changed),earliest_layers=sorted(set(changed),key=lambda k:(int(re.match(r"\d+",k)[0]),k))[:8])
    a,b=([step for step in obj["steps"] if step[0]>0][:len(obj["ids"])] for obj in (x,y))
    topcommon=sorted(set(x["top"])&set(y["top"]))
    different=[i for i in topcommon if x["top"][i][0]!=y["top"][i][0]]
    return dict(first_difference=first,finish=[x["finish"],y["finish"]],lengths=[len(x["ids"]),len(y["ids"])],
                same_ids_and_finish=first is None and x["finish"]==y["finish"],states=state,
                first_logits_difference=min(different,default=None),third=[o["top"].get(3,(None,))[1:] for o in (x,y)],
                first_schedule_difference=diff(a,b),same_history_until_first_difference=a[:first]==b[:first],
                start_geometry=[o[0][1] for o in (a,b)])


def summarize(b,a=None):
    right,lb=scan(b)
    test(lb["arm"]=="B","arm B")
    aligned="--enable-hypic-aligned" in lb["cmd"]
    out={k:compare(right[k+"-30"],right["hot-30"]) for k in ("full","cold","wave") if k+"-30" in right}
    if aligned:
        out["paired"]={k[5:]:compare(right["ref-"+k[5:]],right[k]) for k in right if k.startswith("pair-")}
    if a:
        left,la=scan(a)
        test(la["arm"]=="A" and la["wheel"] is None and
             all(la[k]==lb[k] for k in ("base_env","manifest")) and
             la["plugin_list"]==lb["plugin_list"].replace(",hypic_prefix,",","),"unmatched launch")
        x,y=(list(v["cmd"]) for v in (la,lb))
        for cmd in (x,y):
            cmd[cmd.index("--port")+1]="PORT"
        test(x[-2:]==["--long-prefill-token-threshold","16384"],"native chunk")
        if aligned:
            y.remove("--enable-hypic-aligned")
            test(x==y,"unmatched aligned flags")
        else:
            test(y[-1]=="--enable-hypic" and x[:-2]==y[:-1],"unmatched flags")
        if la["staged"]:
            plan=extract(b)
            order=sum(plan,[])
            test(rows(a/"observe/admission.jsonl")==[[0,[q]] for q in order]+[[16384,g] for g in plan],
                 "unmatched cohorts")
            for q in order:
                row=left["wave-"+str(q)]
                test(row["steps"][0]==(-16383,[(q,0,0,16384)],0),"unexpected native prime")
            out["cohorts"]=plan
        out["split_hot"]=compare(left["split-30"],right["hot-30"])
        out["split_cold"]=compare(left["split-30"],right["cold-30"])
        out["waves"]={k:compare(left[k],right[k]) for k in left if k.startswith("wave-")}
        if aligned:
            out["paired"]["30"]=out["split_hot"]
            if lb["release"]:
                out["scope"]="release"
                test(la["staged"] and rows(b/"observe/release.jsonl")==out["cohorts"],"candidate cohorts")
            for key in ("paired","waves"):
                stats=list(out[key].values())
                test(len(stats)==(1 if key=="paired" and lb["release"] else 8),"missing pairs")
                out[key+"_summary"]=dict(exact=sum(v["same_ids_and_finish"] for v in stats),
                    matched=sum(v["first_schedule_difference"] is None for v in stats),
                    exact_matched=sum(v["same_ids_and_finish"] and v["first_schedule_difference"] is None for v in stats),
                    total=[sum(v["lengths"][i] for v in stats) for i in range(2)])
    return out


if __name__=="__main__":
    print(json.dumps(summarize(*map(Path,sys.argv[1:])),allow_nan=False))
