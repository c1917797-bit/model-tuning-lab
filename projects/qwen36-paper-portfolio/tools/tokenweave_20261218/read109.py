"""Read the pinned S109 diagnostic and independent A69/A72 tap records on yyp."""
from pathlib import Path
from hashlib import sha256
import json
import re
import sys
import fia110


CONTROL = {
    "tw69-f1a.DwFzXn27": ["3285b4ebce8ec5e365866b85a3ef56be71c8d008498dd721e39e5759979fd2a9",
                         "b9685001d20a4b5a5519ebcec147302ad0341beb58e5f1db20014baeb9a122a7",
                         "0d763ca2f5a10fcdd87447e2928cff1a5f04288aa75cacea30631717d366b50e",
                         "faf8641685e954c6f6a661847ad4e7234ed8ab9f1556120568bb92e1c1d31873"],
    "tw72-p32.IxvGtXJx": ["d847c0e7d91a250610b98dc580da5eb0ed6caaefb36c04f4897fe53aae28c2a2",
                         "5e3e1a4cdfe7053ee9d9ad1bdcc4543805cb4fb6859cca45d7fcf8bbc923a666",
                         "b807535937605725d48a740d3e49845394ea7a7b88c9c330dc45f9f6155c0352",
                         "10623b9568114c8a1685c2b64a79471e78fd4116daf2415d9fb19cac8ce05629"],
}
PLUGIN = "dbb710d6f67b27c6bb2fa89802a474bcb3b0883a645f4cda03a3623d865b5e17"
LAYOUT = "a8d51a38e660ae9dd918d95133a6211dc66d6c13a2bdcf7c8444f8cc11ed843c"
LINKS = (("o","o_local"), ("o_norm","up_in"), ("activation","down_in"),
         ("down","down_local"), ("o_skip","down_res"), ("down_norm","ba_in"),
         ("down_norm","qkvz_in"))


def need(ok,why):
    if not ok:
        raise ValueError(why)


def read(path,pin):
    blob=path.read_bytes()
    need(sha256(blob).hexdigest()==pin and not path.is_symlink(),"binding "+path.name)
    return list(map(json.loads,blob.splitlines()))


def different(a,b):
    need(len(a)==len(b)==25,"rows")
    return [i for i,(x,y) in enumerate(zip(a,b)) if x!=y]


def compare(a,b):
    need(a["layer"]==b["layer"] and a["mask"]==b["mask"] and
         len(a["slots"])==len(b["slots"])==13,"FIA layout")
    result={name:[] for name in ("key","value","query","table","score")}
    for j,(left,right) in enumerate(zip(a["slots"],b["slots"])):
        width=2 if j<12 else 1
        for slot in (left,right):
            need((slot["first"],slot["slot"],slot["width"],slot["n"])==
                 (2*j,j,width,left["n"]),"slot")
        for key in ("key","value","table"):
            if left[key]!=right[key]:
                result[key].append(j)
        for key in ("query","score"):
            need(len(left[key])==len(right[key])==width,"width")
            result[key].extend(2*j+n for n in range(width) if left[key][n]!=right[key][n])
    return result


def detail(item,ready):
    snap=item["snap"]
    for field in snap.values():
        need(len(field)==25 and all(re.fullmatch("[0-9a-f]{64}",h) for h in field),"row digests")
    for key in ("query","score"):
        need([x for s in item["slots"] for x in s[key]]==snap[key],"slot order")
    edges={left+"->"+right:different(snap[left],snap[right]) for left,right in LINKS
           if left in snap and right in snap}
    trials=item["replay"]
    need(len(trials)==3 and not trials[0]["score"],"live anchor")
    for trial in trials:
        need(set(trial)==set(trials[0]) and "score" in trial and set(trial)<=set(snap),"replay keys")
        for ids in trial.values():
            need(ids==sorted(set(ids)) and all(type(i) is int and 0<=i<25 for i in ids),"bad row")
    if ready:
        need(len(edges)==len(LINKS) and {"o_in","o_local","o_sum","o_norm","o_skip","up","activation",
              "down_local","down_sum","down_norm","down_skip","ba","qkvz"}<=set(trials[0]),"coverage")
    return dict(boundaries=len(snap),links=len(edges),replayed=len(trials[0]),
                broken_links={k:v for k,v in edges.items() if v},
                trial_differences=[{k:v for k,v in trial.items() if v} for trial in trials])


def check_group(calls):
    need(len(calls)==4,"ranks")
    result={}
    for key in ("o_sum","o_skip","o_norm","down_sum","down_skip","down_norm"):
        arrays=[a["snap"].get(key) for a in calls]
        if all(x is not None for x in arrays):
            diff=sorted(set(i for x in arrays[1:] for i in different(x,arrays[0])))
            result[key]=diff
    return result


def audit(j,pin):
    root=j.parent.parent
    doc,=read(j/"audit.json",pin)
    name=doc["owner"]
    need(re.fullmatch(r"tw109-path\.[A-Za-z0-9]{8}",name) and doc["formal"] is False
         and doc["timing_authorized"] is False and doc["numerical_gate_passed"] is False
         and len(doc["chain109"])==4,"diagnostic")
    service=root/name/"Bobs"
    need(sha256((service/"site/tw_live.py").read_bytes()).hexdigest()==PLUGIN,"installed site")
    groups={3:[],11:[]}
    mixed=[]
    ranks=[]
    for rank,pin in enumerate(doc["chain109"]):
        events=read(service/f"chain109-r{rank}.jsonl",pin)
        need([x["kind"] for x in events]==["mixed","chain"] and
             all(x["rank"]==rank and x["pid"]==events[0]["pid"] and
                 x["plugin"]==PLUGIN for x in events),"target")
        m,b=events
        need(m["step"]<b["step"]==822 and b["layout"]==LAYOUT and
             [v["layer"] for v in b["calls"]]==[3,11],"layout")
        mixed.append(m)
        controls=[]
        for owner,pins in CONTROL.items():
            raw=read(root/owner/"Aobs/q38_tap69"/f"rank-{rank}.jsonl",pins[rank])
            a,=[e for e in raw if e["step"]==822 and e["layout"]==LAYOUT]
            need(a["mode"]=="NONE" and not a["candidate"] and a["rank"]==rank
                 and a["physical"]==rank+2 and [v["layer"] for v in a["calls"]]==[3,11],"control")
            controls.append(a)
        layers=[]
        for index,c in enumerate(b["calls"]):
            i=c["layer"]
            groups[i].append(c)
            u,v=[a["calls"][index] for a in controls]
            layers.append(dict(layer=i,**detail(c,b["ready"]),a69_b=compare(u,c),
                               a72_b=compare(v,c),a69_a72=compare(u,v)))
        ranks.append(dict(rank=rank,ready=b["ready"],layers=layers))
    need(len({(m["step"],m["layout"]) for m in mixed})==1,"mixed alignment")
    scores=[fia110.audit(m["calls"][0]) if len(m["calls"])==1 else
            dict(status="coverage",calls=len(m["calls"]),advance=False) for m in mixed]
    return dict(owner=name,step=822,ranks=ranks,replicated={i:check_group(z) for i,z in groups.items()},
                mixed_step=mixed[0]["step"],scores=scores,formal=False,numerical_gate_passed=False,
                timing_authorized=False,model_throughput_credit=False)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]).resolve(strict=True),sys.argv[2]),
                     sort_keys=True,separators=(",",":"),allow_nan=False))
