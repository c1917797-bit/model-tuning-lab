"""Verify the sole unassisted 32K #017 independent run against A and the rc4 control."""
from pathlib import Path
import sys
import json

from review317 import PACK,CONTROL,read,answers,need,service,geometry


JOB="tw320-free.qQeR1Jsd"
PIN="68f55820fe45d8ca6438c664cc26b1b1555846b6c6ed907819f5be08e7dee3bb"


def verify(l,w):
    row,root,prop=service(l/JOB,PIN,w,"rc4",program="free320.py",wheel=PACK,controlled=False,profile=32)
    need(row["decision"]==read(l/JOB/"terminal.json")["decision"],"closure")
    entry=read(root/"ENTRY_PLAN.json")
    plugins=entry["plugin_env"]["VLLM_PLUGINS"].split(",")
    need(plugins.count("q38_weave")==1 and "q315_route" not in plugins and
         not (root/"route.jsonl").exists() and len(set(row["proof"]["pids"]))==4,"plugin")
    control=read(l/CONTROL/"rc4.json","a9156a3c875b45ad4ef2a5eefe053da040ebcbb77b8392335356c6a01abb23f1")
    need(control["wheel"]==PACK and control["decision"]["witness"],"control")
    old=l.parent/"continuation-48h-20261224T090302Z.xcQBvQAK"
    part=l/"tw200-fill.Sf0MITCl/32/part-017"
    native=old/read(part/"A.score.json")["owner"]/"native"
    tested=l/control["owner"]/"candidate"
    packets=sorted(root.glob("batch-*"))
    steps=geometry(root)
    need(len(packets)==len(steps)==12 and geometry(native)==geometry(tested),"coverage")
    changed=[]
    seen=set()
    total=0
    for path in packets:
        request=read(path/"REQUEST.json")
        a,c,b=[answers(d/path.name,request) for d in (native,tested,root)]
        need(a==c and len(a)==32,"control responses")
        for i,(ref,x) in enumerate(zip(a,b,strict=True),int(path.name.split("-")[-1])):
            seen.add(i)
            total+=len(x[0])
            if ref!=x:
                changed.append(i)
    need(seen==set(range(1995,2379)) and total==row["tokens"] and
         changed==row["versus_AB"][0]["different"] and row["decision"]["same"]==384-len(changed)
         and (steps==geometry(native))==row["decision"]["geometry"],"ledger")
    lost=row["versus_AB"][0]["frozen_lost"]
    ok=not changed and not lost and row["correct"][0]==row["correct"][2] and steps==geometry(native)
    need((ok and row["proof"]["subblock_active"])==row["decision"]["witness"],"decision")
    prop.update(formal=False,lossless=False,free=True,causal_attribution=False,
                same=384-len(changed),different=changed,lost=lost,first=row["prefill"][0],
                geometry=row["decision"]["geometry"],witnessed=row["decision"]["witness"])
    return prop


if __name__=="__main__":
    print(json.dumps(verify(*map(Path,sys.argv[1:])),sort_keys=True))
