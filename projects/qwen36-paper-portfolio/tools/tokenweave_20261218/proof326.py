"""Read-only comparison of four complete HTTP streams against S307 and S262."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from align192 import geometry
from proof310 import answers, read, need


JOBS={
    "rc5":("tw323-free.B9xN55cl","4afa56564b52f967ae355c5b19224b6e158a2e0f63a96f28762224c31245632a","acce528ab853db5b01f0a1359e3ce738ce1ed56325f101191f4d53c2c3f6a93a"),
    "rc6":("tw325-free.VjsycXkj","3629c6f8d6dcf0d7978e5c4c0ae294adcea58f786ba05a4fd5874d470eb80724","f1ecffa0f13eaf7d682d5e7a491be2b33c8ab336aa43e2a6e1206a36f4bd7ef3"),
}


def check(l):
    sealed=read(l/"tw309-pair.oaKISkkI/check.json",
                "6e0ab4c0384ac52ba001519ca1c6e01919dda3d514d1500da245e62e2c1f84a6")["services"]
    refs={}
    for arm in ("A","D"):
        r=read(l/"tw262-native.sb9ZtsYY"/("audit"+arm+".json"),sealed[arm]["audit"])
        need(r["owner"]==sealed[arm]["owner"] and r["full_steps"],"native replay")
        refs[arm]=l/r["owner"]/"diagnostic"
    old=read(l/"tw307-remaining.Kkn8k53Y/result122.json",
             "c621d37e1b2222e1cb01ed08331177bc3baa7266cdfbd0b888f54805e210fcd6")
    refs["rc2"]=l/old["owner"]/"candidate"
    part=l/"tw195-resume.4gXHL2fW/32/part-122"
    refs["original"]=l/read(part/"A.score.json")["owner"]/"native"
    details={}
    for label,(folder,wheel,launch) in JOBS.items():
        job=l/folder
        meta=read(job/"identity.json")
        need(meta==read(l/(folder.split("-")[0]+"-claim.json")) and
             meta["launch"]==launch==sha256((job/"launch.sha256").read_bytes()).hexdigest(),"identity")
        term=read(job/"terminal.json")
        rec=read(job/"result122.json",term["audit"])
        root=l/rec["owner"]/"candidate"
        plan=read(root/"ENTRY_PLAN.json")
        need(read(root.parent/"exit_code")==0 and rec["wheel"]==wheel==plan["wheel"]
             and rec["free"] and not plan["profiling"] and rec["reference"]==old["reference"]
             and rec["manifest"]==sha256((root.parent/"candidate.sha256").read_bytes()).hexdigest(),"release")
        text=(root/"server.stdout").read_text(errors="replace").splitlines()
        stop=next((i for i,line in enumerate(text) if "[shutdown]" in line),len(text))
        errors=[i for i,line in enumerate(text) if "EngineDeadError:" in line]
        need(all(i>stop for i in errors),"run error")
        if label=="rc6":
            need(not rec["proof"]["direct_calls"] and not rec["proof"]["projection_rows"]
                 and not list((root/"q38_weave").glob("rank-*.jsonl")),"projection override")
            for rank in range(4):
                records=(root/f"q38_weave/vtc22/vtc22-{rank}.jsonl").read_bytes().splitlines()
                need([json.loads(r)["event"] for r in records]==["init","bound"],"VTC override")
        details[label]=dict(engine_dead_after_shutdown=bool(errors),audit=term["audit"])
        refs[label]=root
    streams={}
    shapes={name:geometry(root) for name,root in refs.items()}
    for name,root in refs.items():
        seq=[]
        for start,count in ((15435,32),(15467,32),(15499,26)):
            p=f"batch-{start:05d}"
            batch=answers(root/p,read(refs["original"]/p/"REQUEST.json"))
            need(len(batch)==count,"width")
            seq.extend(batch)
        streams[name]=seq
    need(streams["original"]==streams["A"] and streams["D"]==streams["rc2"],"historical pairing")
    for actor in JOBS:
        details[actor]["comparisons"]={}
        for name in ("original","D","rc2","rc5"):
            same=[x==y for x,y in zip(streams[name],streams[actor],strict=True)]
            packets=[sum(same[:32]),sum(same[32:64]),sum(same[64:])]
            details[actor]["comparisons"][name]=dict(same=sum(same),packets=packets,
                     steps=shapes[name]==shapes[actor],targets=[same[n-15435] for n in (15468,15478)])
    return dict(observed=details,formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1])),sort_keys=True))
