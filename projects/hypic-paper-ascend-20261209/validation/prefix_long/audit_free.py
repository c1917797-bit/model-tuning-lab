"""Audit natural requests. Refuse all cohort/release order files in these runs."""
from pathlib import Path
import json
import sys
from compare_long import test
from audit_aligned import scan, compare, read, rows
from stage_free import free_sources
from stage_blocks import fixed_sources
from stage_online import online_sources
from audit_integrity import validate
from stage_layout import layout_sources
from compare_long import protocol
from row_layout import fingerprint
from hashlib import sha256

DEV3="d3019a88ed575f2c5eac32e9f2262346a31cdfe4b89bf5fe8dfd5eb74f669df6"
DEV4="d0b5bc806e7157d7d1c377241b9a036e393133a3a16a6031524331d20d63dc07"


def load_run(p,which):
    base=Path(__file__).resolve().parent
    original=which=="free"
    phases=["first","native","second","control"] if original else ["first","second"]
    scripts=free_sources(base) if original else fixed_sources(base,strict=which=="strict")
    if which in ("online","layout"):
        scripts=layout_sources(base) if which=="layout" else online_sources(base)
    test(which in ("free","strict","blocks","online","layout"),"protocol")
    free=dict(scripts=scripts,wheel=DEV3 if original else DEV4,phases=phases)
    cases,la=scan(p,free=free)
    flag="--enable-chunked-prefill" if original or which in ("online","layout") else "--no-enable-chunked-prefill"
    cmd=la["cmd"]
    if which in ("online","layout"):
        test(la["online"]==sha256(scripts["online_prefill.py"].encode()).hexdigest(),"online scheduler")
        test(cmd[-4:]==["--max-num-scheduled-tokens","16384","--scheduler-cls","online_prefill.PrefillFirst"],
             "scheduler config")
        cmd=cmd[:-4]
    test(cmd.count(flag)==1 and cmd[-2:]==["--long-prefill-token-threshold","16384"]
         and cmd[cmd.index("--max-num-batched-tokens")+1]=="40960" and
         ("--enable-hypic-aligned" in cmd)==(la["arm"]=="B"),"service config")
    names={o["rid"]:k for k,o in cases.items()}
    for c in cases.values():
        c["parts"]={}
        c["geometry"]=[]
    for rank in range(4):
        for e in rows(p/f"observe/events-{rank}.jsonl"):
            if e["event"]!="core":
                continue
            c=cases[names[e["id"]]]
            c.setdefault("_core_events",[]).append(e)
            test(c["q"]==30 and e["rank"]==rank and e["offset"]+e["n"]<=e["width"],"invalid trace")
            if rank==0 and e["layer"]==0:
                c["geometry"].append([e[x] for x in ("start","n","offset","width","fused_available")])
            for part,windows in e["parts"].items():
                for anchor,h in windows.items():
                    key=(e["layer"],part,int(anchor),rank)
                    test(key not in c["parts"] and len(h)==64,"duplicate digest")
                    c["parts"][key]=h
    if which=="layout":
        test(la["layout"]==sha256(scripts["row_layout.py"].encode()).hexdigest(),"layout source")
        keys={x["index"]:fingerprint(x["prompt"]) for x in protocol()}
        mapping={c["rid"]:c["q"] for c in cases.values()}
        layouts=None
        for rank in range(4):
            observed=[]
            for e in rows(p/f"observe/events-{rank}.jsonl"):
                if e["event"]=="layout":
                    before,after=e["before"],e["after"]
                    test(len(before)==len(set(before)) and
                         sorted(before,key=lambda r:keys[mapping[r]])==after,"wrong permutation")
                    observed.append([[mapping[r] for r in group] for group in (before,after)])
                if e["event"]=="sample" and len(e["rows"])>1:
                    test(all(r["start"]>=32768 and r["n"]==1 for r in e["rows"]),"mixed prefill")
                    ordered=[keys[r["q"]] for r in e["rows"]]
                    test(ordered==sorted(ordered),"physical order drift")
            test(sum(len(pair[0])==8 for pair in observed)>=2,"missing full decode waves")
            test(layouts is None or layouts==observed,"inconsistent physical ordering")
            layouts=observed
        la["placements"]=layouts
    validate(cases,la)
    return cases,la


def details(a,b):
    v=compare(a,b)
    out={"first":v["first_difference"],"exact":v["same_ids_and_finish"],"lengths":v["lengths"],
         "logits":v["first_logits_difference"],"schedule":v["first_schedule_difference"]}
    if a["q"]!=30:
        return out
    out.update(geometry=[a["geometry"],b["geometry"]],states=v["states"],third=v["third"])
    keys=set(a["parts"])&set(b["parts"])
    summary={}
    for layer in (0,1,2,4):
        by={}
        for part in ("qkv","b","a","core"):
            matched=[k for k in keys if k[:2]==(layer,part)]
            diff=[k for k in matched if a["parts"][k]!=b["parts"][k]]
            by[part]=[len(diff),len(matched),min((k[2] for k in diff),default=None)]
        summary[layer]=by
    out["windows"]=summary
    return out


def wave(a,b,x,y):
    result={str(s["q"]):details(s,b[y+"-"+str(s["q"])]) for k,s in a.items() if k.startswith(x+"-")}
    test(len(result)==8,"wrong wave")
    return dict(exact=sum(v["exact"] for v in result.values()),
                same_first_five=sum(v["logits"] is None for v in result.values()),
                same_geometry=sum(v["schedule"] is None for v in result.values()),
                tokens=[sum(v["lengths"][i] for v in result.values()) for i in range(2)],cases=result)


def report(which,p,q=None):
    a,la=load_run(p,which)
    out={"protocol":which,"arm":la["arm"],"repeat":wave(a,a,"first","second")}
    if which=="layout":
        out["A_placements"]=la["placements"]
    if which=="free":
        test(q is None and la["arm"]=="B","bypass study")
        out["native_repeat"]=wave(a,a,"native","control")
        out["mixed1"]=wave(a,a,"native","first")
        out["mixed2"]=wave(a,a,"control","second")
        out["single"]=details(a["cold-30"],a["hot-30"])
        out["hot_free"]=details(a["hot-30"],a["first-30"])
    elif q is not None:
        b,lb=load_run(q,which)
        if which=="layout":
            out["B_placements"]=lb["placements"]
        test(la["arm"]=="A" and lb["arm"]=="B" and la["wheel"] is None,"arms")
        x,y=(list(v["cmd"]) for v in (la,lb))
        for cmd in (x,y):
            cmd[cmd.index("--port")+1]="PORT"
        y.remove("--enable-hypic-aligned")
        test(x==y and all(la[k]==lb[k] for k in ("base_env","manifest","observer","client","launcher"))
             and la["plugin_list"]==lb["plugin_list"].replace(",hypic_prefix,",","),"unmatched pair")
        out["single"]=details(a["split-30"],b["hot-30"])
        out["cold"]=details(a["split-30"],b["cold-30"])
        out["candidate_repeat"]=wave(b,b,"first","second")
        out["pair1"]=wave(a,b,"first","first")
        out["pair2"]=wave(a,b,"second","second")
    return out


def accept(result):
    test(result["protocol"]!="free" and result["arm"]=="A","expected independent arms")
    test(result["cold"]["states"][16384]["changed"]==0,"cold prefix")
    for group in ("single","cold"):
        test(result[group]["exact"] and result[group]["logits"] is None and
             result[group]["states"][32768]["changed"]==0,group)
    for group in ("repeat","candidate_repeat","pair1","pair2"):
        test(result[group]["exact"]==8 and result[group]["same_first_five"]==8,group)
        test(result[group]["cases"]["30"]["states"][32768]["changed"]==0,"q30 "+group)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("protocol",choices=["free","strict","blocks","online","layout"])
    parser.add_argument("primary",type=Path)
    parser.add_argument("candidate",nargs="?",type=Path)
    parser.add_argument("--diagnostic-only",action="store_true")
    args=parser.parse_args()
    if args.diagnostic_only != (args.candidate is None):
        parser.error("single-arm reports require --diagnostic-only, paired admission requires A B")
    result=report(args.protocol,args.primary,args.candidate)
    print(json.dumps(result,allow_nan=False),flush=True)
    if not args.diagnostic_only:
        accept(result)
