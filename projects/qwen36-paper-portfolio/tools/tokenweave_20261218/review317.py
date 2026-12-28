"""Read-only S315 to S317 verification. Compare full HTTP tuples, independently of scoring."""
import json
from pathlib import Path
import sys
from evidence314 import read,need,answers,geometry,service,ROOT,stamp
from hashlib import sha256


PACK="85bcfa975168cb8b04dc86e623ba6b623ebff666eb4abefd179d68069c244df7"
CONTROL="tw316-cold.mVkyZFTv"
C="80302e38252492342a53ade4e6b65691687cc519023d7cc40133653ac4927e30"
HOLDOUT="tw317-held.gD4kBBhM"
H="f9981bdcce040a2b419eebc2009ab8e70e20ae443fb1430f3386bc586856bdc1"


def route(l):
    job=l/"tw315-probe.7r5hpMEH"
    data=read(job/"rc3.json","81d443b880d421110cae8c33978219409e8b8605ccc24548b48251c32359f5b5")
    need(read(job/"terminal.json","7975b41e6c48a4afe9ddb7c048a5635a1025eec189fd0bb0d06c2babe54dbdb6")
         ["decision"]==data["decision"],"probe terminal")
    owner=l/data["owner"]
    rows=data["observations"]
    need(read(owner/"exit_code")==0 and sha256((owner/"candidate.sha256").read_bytes()).hexdigest()==
         data["manifest"] and rows==[json.loads(x) for x in
         (owner/"candidate/route.jsonl").read_bytes().splitlines()],"route manifest")
    need([z["kind"] for z in rows]==["UTILITY","UTILITY","ADD"] and
         all([z["pid"]]==data["proof"]["core"] and z["registered"] and z["running"] and
             not z["work"] and z["blocking"] for z in rows),"control sequence")
    last=rows[-1]
    need(last["call"][:2]==[["vllm.v1.engine.core","_process_input_queue",1446],
                             ["q38_weave.intake","intake",275]] and last["peer"] and last["same"] and
         last["short_key"] and last["latest"] and last["width"]==1 and not last["abort"] and
         data["decision"]["same"]==[7,32,32],"route")
    return data["pressure"]["h"]


def check(l,workspace,free):
    name,pin,prog=(HOLDOUT,H,"hold317.py") if free else (CONTROL,C,"check316.py")
    row,root,prop=service(l/name,pin,workspace,"rc4",program=prog,wheel=PACK,controlled=not free)
    need(row["decision"]==read(l/name/"terminal.json")["decision"],"terminal")
    plan=read(root/"ENTRY_PLAN.json")
    plugins=plan["plugin_env"]["VLLM_PLUGINS"].split(",")
    need(plugins.count("q38_weave")==1 and "q315_route" not in plugins and
         not (root/"route.jsonl").exists() and len(set(row["proof"]["pids"]))==4,"plugins")
    old=l.parent/"continuation-48h-20261224T090302Z.xcQBvQAK"
    if free:
        proof=row["proof"]
        guards=proof["guard"]
        need(len(guards)==4 and {a["pid"] for a in guards}==set(proof["pids"]) and
             proof["resident"]==692 and proof["cache_tokens"]==735281 and
             "--num-gpu-blocks-override" not in plan["argv"],"64K")
        part=old/"tw180-release.PXYluumt/64/part-071"
        refs=[old/read(part/(a+".score.json"))["owner"]/role
              for a,role in (("A","native"),("B","candidate"))]
    else:
        pair=route(l)
        obs=read(root/"pressure.json")
        need(obs==row["pressure"] and obs["h"]==pair==[stamp(p) for p in
             read(root/"batch-01995/REQUEST.json")["prompt"][:2]] and [obs["pid"]]==row["proof"]["core"]
             and obs["first"]+obs["left"]==2 and obs["first"]==row["prefill"][0][0] and
             obs["activated"]==obs["cold"]==obs["solo"]==prop["activated"]==(obs["first"]==1),
             "first batch")
        part=l/"tw200-fill.Sf0MITCl/32/part-017"
        refs=[old/read(part/"A.score.json")["owner"]/"native"]
        for arm in ("rc2","rc3"):
            ref=read(l/ROOT/(arm+".json"))
            need(ref["pressure"]["h"]==pair,"paired input")
            refs.append(l/ref["owner"]/"candidate")
    paths=sorted(root.glob("batch-*"))
    steps=geometry(root)
    need(len(paths)==len(steps)==12 and len(row["correct"])==3,"full shard")
    changed=[]
    base=[]
    restored=[]
    total=0
    for path in paths:
        body=read(path/"REQUEST.json")
        responses=[answers(src/path.name,body) for src in [root]+refs]
        need(len(responses[0])==32 and all(r==responses[2] for r in responses[3:]),"controls")
        for i,(current,a,b,*rest) in enumerate(zip(*responses,strict=True),int(path.name.split("-")[-1])):
            total+=len(current[0])
            if a!=b:
                base.append(i)
                if a==current:
                    restored.append(i)
            if a!=current:
                changed.append(i)
    geom=[steps==geometry(src) for src in refs]
    losses=row["versus_AB"][0]["frozen_lost"]
    recorded=row["versus_AB"][0]["same"] if free else row["decision"]["same"]
    need(total==row["tokens"] and changed==row["versus_AB"][0]["different"] and
         len(base)==(0 if free else 25) and 384-len(changed)==recorded,"roster")
    clean=not changed and geom[0] and not losses and row["correct"][0]==row["correct"][2]
    need(row["decision"]["witness"]==(clean and (all(geom) if free else
         prop["activated"] and row["proof"]["subblock_active"])),"decision")
    prop.update(free=free,geometry=geom,first=row["prefill"][0],same=384-len(changed),
                restored=restored,remaining=sorted(set(base)&set(changed)),
                new=sorted(set(changed)-set(base)),lost=losses,
                witnessed=row["decision"]["witness"],formal=False,lossless=False)
    return prop


if __name__=="__main__":
    l,workspace=map(Path,sys.argv[1:3])
    need(sys.argv[3:] in (["controlled"],["free"]),"arguments")
    print(json.dumps(check(l,workspace,sys.argv[3]=="free"),sort_keys=True))
