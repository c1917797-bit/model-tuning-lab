"""Independent service/HTTP verification. Never run or start a model."""
from hashlib import sha256
from pathlib import Path
import json
import subprocess as sp
import sys
from proof310 import answers, read, need
from pressure311 import stamp
from align192 import geometry


ROOT="tw311-pair.wv8Qvgqr"
PIN="32d29f5fe6c7bd124c3ebcf823426193ce5690f5db45bae175ab7a4121629208"
S314="tw314-held.xKljksNx"
SEAL="2eca35ac8dbbc9e1929c8039ebf8c2e2588362227b4c57d9775ded73bc32963d"
WHEELS={"rc2":"a6c125d79d6c70c00146b397b1937af72e9687a80bec8bd614dc503579e62c7b",
        "rc3":"9a7cf568a6c6fb4bb5efa0f0625ef1ef157a76863499c74f576a1e3f8e65ebb8"}


def service(job,pin,workspace,arm,*,program=None,wheel=None,controlled=None,profile=64):
    pair=job.name==ROOT if controlled is None else controlled
    name=job.name.split("-")[0]
    trace=job.parent/(name+"-claim.json")
    expected=WHEELS[arm] if wheel is None else wheel
    ident=read(trace)
    need(ident==read(job/"identity.json") and ident["launch"]==pin and
         ident["folder"]==job.name,"controller")
    need(not (job/"failure.json").exists() and read(job/"terminal.json")["formal"] is False,"terminal")
    need(sha256((job/"launch.sha256").read_bytes()).hexdigest()==pin,"bundle")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=job,check=True)
    file=job/(program or ("pair311.py" if pair else "hold314.py"))
    path=job/(arm+".json" if pair else "result64.json")
    need(profile in (32,64),"profile")
    if not pair:
        path=job/f"result{profile}.json"
    raw=sp.check_output([sys.executable,"-B",str(file),"audit",pin,arm if pair else str(profile)],
                        cwd=workspace,timeout=420)
    need(path.read_bytes()==raw,"original audit")
    row=json.loads(raw)
    need(row["wheel"]==expected and row["launch"]==pin and row["free"] is (not pair)
         and row["formal"] is False and row["lossless"] is False,"scope")
    root=job.parent/row["owner"]/"candidate"
    plan=read(root/"ENTRY_PLAN.json")
    env=plan["plugin_env"]
    need(plan["wheel"]==expected and not plan["profiling"] and
         read(root.parent/"exit_code")==0,"service")
    need(("q311_pair" in env["VLLM_PLUGINS"].split(",")) is pair and
         (root/"pressure.json").exists()==pair,"fixture")
    text=(root/"server.stdout").read_text(errors="replace").splitlines()
    stop=next((i for i,line in enumerate(text) if "[shutdown]" in line),len(text))
    errors=[i for i,line in enumerate(text) if "EngineDeadError:" in line]
    need(all(i>stop for i in errors),"engine failure before shutdown")
    props=dict(audit=sha256(raw).hexdigest(),owner=row["owner"],manifest=row["manifest"],
               engine_dead_after_shutdown=bool(errors),correct=row["correct"],direct=row["proof"]["direct_calls"],
               tokens=row["tokens"],activated=row["proof"].get("cold_active",False),cache=row["proof"].get("cache_tokens"))
    return row,root,props


def compare(l,w,y=None):
    prior=read(l/"tw304-resume.KF161h3v/result32.json",
               "07c924ae0e9b1aec42b5b5be0f06b1010d159b88f6dfefb093eb6dd882820499")
    original=l/prior["owner"]/"candidate"
    old=l.parent/"continuation-48h-20261224T090302Z.xcQBvQAK"
    origin=old/read(l/"tw200-fill.Sf0MITCl/32/part-017/A.score.json")["owner"]/"native"
    data={}
    for arm in WHEELS:
        row,root,out=service(l/ROOT,PIN,w,arm)
        packets=sorted(root.glob("batch-*"))
        obs=read(root/"pressure.json")
        need(len(packets)==12 and obs==row["pressure"] and [obs["pid"]]==row["proof"]["core"],"engine")
        need(obs["h"]==[stamp(t) for t in read(packets[0]/"REQUEST.json")["prompt"][:2]],"pair input")
        need(obs["first"]+obs["left"]==2 and obs["first"]==row["prefill"][0][0],"pair size")
        need(obs["cold"]==obs["solo"]==obs["activated"] and obs["first"]==2-int(obs["activated"])
             and (arm=="rc3" or not obs["activated"]),"branch")
        af=geometry(origin)
        cf=geometry(root)
        need(len(af)==len(cf)==12,"geometry")
        changed=[]
        versus=[]
        for path in packets:
            body=read(path/"REQUEST.json")
            first=int(path.name.split("-")[-1])
            rows=[answers(h/path.name,body) for h in (origin,original,root)]
            for j,(a,b,c) in enumerate(zip(*rows,strict=True),first):
                if a!=c:
                    changed.append(j)
                if b!=c:
                    versus.append(j)
        need(changed==row["versus_AB"][0]["different"] and row["decision"]["same"]==384-len(changed),"roster")
        out.update(first=row["prefill"][0],same=384-len(changed),different=changed,
                   versus_original_rc2=versus,matched_packets=sum(a==b for a,b in zip(af,cf,strict=True)),
                   frozen_lost=row["versus_AB"][0]["frozen_lost"])
        data[arm]=out
    original_changes=prior["versus_AB"][0]["different"]
    recovered=set(data["rc2"]["different"])-set(data["rc3"]["different"])
    introduced=set(data["rc3"]["different"])-set(data["rc2"]["different"])
    result=dict(pair=data,recovered=sorted(recovered),introduced=sorted(introduced),
                rc2_reproduced=not data["rc2"]["versus_original_rc2"],
                all_original_changes_fixed=not(set(original_changes)&set(data["rc3"]["different"])),
                formal=False,lossless=False,accepted=False)
    if y is not None:
        row,root,out=service(l/S314,SEAL,y,"rc3")
        expected=old/read(old/"tw180-release.PXYluumt/64/part-071/A.score.json")["owner"]/"native"
        changed=[]
        n=0
        for path in sorted(root.glob("batch-*")):
            body=read(path/"REQUEST.json")
            for j,(a,b) in enumerate(zip(answers(expected/path.name,body),answers(path,body),strict=True),
                                     int(path.name.split("-")[-1])):
                n+=1
                if a!=b:
                    changed.append(j)
        need(n==384 and changed==row["versus_AB"][0]["different"],"independent sample")
        out.update(same=n-len(changed),different=changed,steps=geometry(expected)==geometry(root),
                   frozen_lost=row["versus_AB"][0]["frozen_lost"],free=True)
        result["holdout"]=out
    return result


if __name__=="__main__":
    print(json.dumps(compare(*map(Path,sys.argv[1:])),sort_keys=True))
