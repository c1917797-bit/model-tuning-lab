"""Read-only, same-stream counterexamples for Q32/20 and Q64/13.
Run from the tools checkout after rechecking the individual owners.
Historical runs with a different client or scheduling policy stay diagnostic.
"""
import json
from hashlib import sha256
from pathlib import Path
import argparse

from free26_sse import read,first,check


CASES={
    32768:(20,280,{
      "A1":"ppas-q32-A-probe02.zpMY6PPS/native",
      "A2":"tw19-a32-r2.1ZS7mGtE/native",
      "parent":"tw22-sm32.h2hqVmGl/candidate",
      "verify":"tw26-cv.9PbeK9jV/candidate",
      "measure":"tw26-cm.0sA8Nq8d/candidate",
      "preconnect":"tw21-fan2.rZuL3FW6/native",
      "layout_observer":"tw19-la.itYWC5dk/Aobs"}),
    65536:(13,27,{
      "A1":"q64cap-A-natural02.yGux2Bo8/native",
      "A2":"tw19-a64-r2.nlf841SX/native",
      "parent":"tw23-gm.XDhmBA0d/candidate",
      "verify":"tw26-lv.wqyNUjTF/candidate",
      "measure":"tw26-lm.LYqUAkCe/candidate",
      "ordered23":"tw23-ra.retry1.5eUvYvum/Aobs",
      "ordered24":"tw24-r2.edWxki23/Aobs"})}


def core(plan):
    argv=list(plan["argv"])
    i=argv.index("--port")+1
    check(argv[i]==str(plan["port"]),"API port")
    argv[i]="PORT"
    return argv,plan["pins"],plan["base_env_sha"]


def events(path,index,slot,width):
    import free_compare as fc
    d=json.loads((path/"client"/"CLIENT_RESULT.json").read_bytes())
    summary=d["measured"][index]
    r=fc.case(path/"client"/summary["key"],summary,width,True)
    cursor=0
    for i,w in enumerate(r["widths"]):
        if cursor<slot<=cursor+w:
            return dict(index=i+1,count=w,offset=slot-cursor-1,previous_singletons=r["widths"][:i].count(1))
        cursor+=w
    raise ValueError("unmapped token")


def load(root,name,width,key,label):
    path=root/name
    owner=path.parent
    check(owner.parent==root and not owner.is_symlink() and not path.is_symlink()
          and (owner/"exit_code").read_text().strip()=="0","owner")
    pathplan=path/"ENTRY_PLAN.json"
    plan=json.loads(pathplan.read_bytes())
    plugins=[p["key"] for p in plan.get("spec",{}).get("plugins",[])]
    if label=="preconnect":
        check(plan["arm"]=="A" and plan["fan21"] and plan["profiling"] is False
              and not plugins and plan["simultaneous"],"preconnected native")
    elif label.startswith("ordered"):
        check(plugins==["q38_observe","q38_wave"] and plan["arm"]=="Aobs"
              and plan["ordered_api_only"] and not plan["free_admission"],"ordered observer")
    elif label=="layout_observer":
        check(plugins==["q38_observe","q38_layout"] and plan["arm"]=="Aobs","layout observer")
    result=json.loads((path/"client"/"CLIENT_RESULT.json").read_bytes())
    check(not result["error"] and len(result["measured"])==result["concurrency"]==32
          and all(v["ok"] and v["output_tokens"]==512 for v in result["measured"]),"BS32")
    req,ids=read(path/"client"/key,width)
    meta=dict(source=name,entry=sha256(pathplan.read_bytes()).hexdigest(),
              sse=sha256((path/"client"/key/"response.sse").read_bytes()).hexdigest(),
              manifest=sha256((owner/"SHA256SUMS").read_bytes()).hexdigest(),plugins=plugins)
    return core(plan),req,ids,meta


def compare(rows,pos):
    a=rows["A1"]
    v=rows["verify"]
    m=rows["measure"]
    check(first(a,m)==first(a,v)==pos and m[:pos]==v[:pos],"historical split drift")
    return {k:dict(first_vs_A1=first(a,x),first_vs_V=first(v,x),first_vs_M=first(m,x),
              same_alternative=x[:pos]==m[:pos]) for k,x in rows.items()}


def cohort(root,width):
    i,pos,owners=CASES[width]
    key=f"request-{i:02}"
    items={k:load(root,name,width,key,k) for k,name in owners.items()}
    for k,item in items.items():
        check(item[:2]==items["A1"][:2],"request or runtime differs "+k)
    rows=compare({k:v[2] for k,v in items.items()},pos)
    for k,name in owners.items():
        rows[k]["packet"]=events(root/name,i,pos,width)
    return dict(width=width,prompt=key,position=pos,comparison=rows,
                manifests={k:v[3] for k,v in items.items()},causal_attribution=False,
                formal=False,same_schedule=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    opt=cli.parse_args()
    print(json.dumps([cohort(opt.root.resolve(strict=True),w) for w in CASES],sort_keys=True))
