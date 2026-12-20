"""Two native services replaying two different observed input orders.

No candidate loaded. Compare the reconstructed HTTP and scheduler trace
against the corresponding original, without feeding any generated values.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace as NS
import replay23 as prev
from replay23 import p, private, check, digest, sha, nat, base

HERE=Path(__file__).resolve().parent
WANTED=("request-15","request-25","request-28","request-30")
SOURCE={"A":"tw23-pa.Mv47P7yi","R":"tw23-ra.retry1.5eUvYvum"}
CONTROL={"A":"tw23-pa-audit.json","R":"tw23-ra.retry1-audit.json"}
PINS={"tw23-pa-audit.json":"06bdac3ed2d60f35d411bed2fb07004b0a221ef628374a8b3d3196df809bdce7",
      "tw23-ra.retry1-audit.json":"effbf6cd2e24502adece0be86ee8a62cbc1e6559957aef895edb52114b3d184b",
      "replay23.py":"96c7f1d2470f083e2e9847d36579a94acba991b2206b6f3ab4aebca7dcf35a0b",
      "probe23.py":"0e56fd106358106348c2d27ba6daaf2d671ed38dc06d5a339001484b7a32edfd"}


def setup(h,frozen,arm):
    for k,v in PINS.items():
        check(digest(HERE/k)==v,"pin drift "+k)
    ctx=p.setup(h,frozen)
    if arm=="A":
        ref=p.inspect(ctx,ctx.scope/SOURCE[arm],"Aobs")
    else:
        replay,_=prev.prepare(ctx,ctx.scope/"tw23-pb.YXMjL1go")
        ref=prev.inspect(replay,ctx.scope/SOURCE[arm])
    summary=ref[0]["summary"]
    check(p.read(HERE/CONTROL[arm])["Aobs"]==json.loads(json.dumps(summary)),"original receipt")
    keys=nat.sequence(ref[0]["layout"],map(nat.tw_wave.content,ctx.prompts))
    window=nat.render(keys)
    wanted={ref[1]["records"][k]["prompt"]:k for k in WANTED}
    check(len(wanted)==len(WANTED),"hash identity")
    ext=p.blob(HERE/"state24_fx.py")
    def render(source):
        extra=("\nALIGN24="+repr(wanted)+"\n").encode()
        body=p.render(source)+extra+ext
        compile(body,"<tw_observe.state24>","exec")
        return body
    body=render(p.blob(HERE/"tw_observe.py"))
    files={"tw_wave.py":window,"tw_observe.py":body}
    class Site:
        def __truediv__(self,key):
            if key in files:
                return NS(read_bytes=lambda:files[key])
            check(key=="tw_capture.py","non-native plugin")
            return HERE/key
    ctx.mp=NS(stage=private(ctx.mp.stage,HERE=Site()))
    ctx.keys=keys
    ctx.binding=dict(source=SOURCE[arm],control=PINS[CONTROL[arm]],arm=arm,order_sha256=sha("".join(keys).encode()),
                     layout=summary["layout_sha256"],window=sha(window),extension=sha(ext),observer=sha(body))
    proxy=NS(stack=p.stack,OBSERVER=sha(body),EXTENSION=p.EXTENSION,
             first_audit=private(p.free.first.audit,render=render),
             projection=private(p.projection,OBSERVER=sha(body)))
    expected=private(prev.expected,p=proxy,__file__=__file__)
    inspect=private(prev.inspect,p=proxy,expected=expected)
    check(base.q64.sha_env(ctx.env)==ctx.env_sha,"base drift")
    return ctx,ref,expected,inspect


def read_trace(ctx,arm,first,owner):
    folder=owner/"Aobs"/"state24"
    paths=[folder/f"rank-{i}.jsonl" for i in range(4)]
    check(not folder.is_symlink() and set(folder.iterdir())==set(paths),"trace inventory")
    by={first["records"][k]["prompt"]:k for k in WANTED}
    expected=[]
    for frame in arm["layout"]:
        layout=[r[:3] for r in frame]
        rows=[]
        offset=0
        for slot,(key,start,q) in enumerate(layout):
            if key in by and start<65536:
                rows.append(dict(key=by[key],start=start,q=q,slot=slot,offset=offset))
            offset+=q
        if rows:
            expected.append((p.fx._fingerprint23(layout),rows))
    records=[]
    heads=[]
    for rank,path in enumerate(paths):
        head,*lines=map(json.loads,p.blob(path).splitlines())
        sampler=owner/"Aobs"/"q38_observe"/f"sample-{rank}.jsonl"
        pid=json.loads(p.blob(sampler).splitlines()[0])["pid"]
        check(head["rank"]==rank and head["physical"]==rank+2 and head["pid"]==pid and head["layer"]==0 and
              head["source"]==ctx.binding["observer"] and len(lines)==len(expected),"worker binding")
        heads.append(head)
        current={}
        for (finger,rows),event in zip(expected,lines):
            check(event["layout"]==finger and len(event["rows"])==len(rows),"step mismatch")
            for orig,actual in zip(rows,event["rows"]):
                check(all(actual[k]==v for k,v in orig.items()),"logical row")
                loc=(orig["key"],orig["start"])
                check(loc not in current and orig["q"]>2 and actual["has_initial"]==bool(loc[1]),"origin")
                current[loc]=actual
        check(not records or set(current)==set(records[0]),"rank inventory")
        records.append(current)
    fields=Counter()
    for k,d in records[0].items():
        fields.update(d["data"].keys())
        for rr in records[1:]:
            check(set(d["data"])==set(rr[k]["data"]),"rank coverage")
    return records,dict(heads=heads,segments_per_rank=len(records[0]),fields_per_rank=fields,
                        traces={x.name:digest(x) for x in paths})


def audit(ctx,ref,inspect,owner):
    new=inspect(ctx,owner)
    a,x,u=new
    b,y,v=ref
    align=nat.align(a,b)
    startup=p.free.first.compare(x,y)
    totals=prev.all_rows(u,v)["totals"]
    records,state=read_trace(ctx,a,x,owner)
    gates=dict(trajectory=align["same_layout"],http=align["http"]["measured_exact"]==32
               and align["http"]["warm_exact"]==2,
               order=a["first"]==a["dispatched"]==ctx.keys[2:],
               hidden=startup["counts"]["same_hidden"]==32,logits=startup["counts"]["same_logits"]==32,
               events=all(v==n for k,n in (("warm_matches",1024),("measured_matches",16384))
                          for v in align[k].values()),
               anchors=all(totals[k]==408 for k in ("same_input","same_before","same_after","same_placement")))
    return dict(owner=owner.name,prior_order=ctx.binding,observed_only=True,formal=False,
                model=a["summary"],gates=gates,reproduced=all(gates.values()),
                anchors=totals,alignment=align,initial=startup["counts"],state=state),records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","audit"))
    parser.add_argument("arm",choices=("A","R"))
    for name in ("helpers","frozen","owner"):
        parser.add_argument("--"+name,type=Path,required=name!="owner")
    opt=parser.parse_args()
    check(bool(opt.owner)==(opt.action=="audit"),"audit owner")
    ctx,ref,expected,inspect=setup(opt.helpers.resolve(strict=True),opt.frozen.resolve(strict=True),opt.arm)
    if opt.action=="run":
        private(base.run,expected=expected)(ctx,"Aobs")
        return
    if opt.action=="plan":
        plan,_=expected(ctx,Path("/plan/Aobs"),"Aobs",1)
        result=dict(binding=ctx.binding,launcher=plan["launcher_sha"],plugins=plan["plugin_hashes"],
                    env=plan["plugin_env"],formal=False,plan_only=True)
    else:
        result,_=audit(ctx,ref,inspect,opt.owner.resolve(strict=True))
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if not result.get("reproduced",True):
        raise SystemExit(2)


if __name__=="__main__":
    main()
