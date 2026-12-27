"""Offline readback of device-free transport evidence, including rejected variants."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess as sp
import sys
from burst230 import check
from overlap267 import verify

JOBS={
    265:("tw265-wire.e4hTKSf1","5184f9a60fbf725b919e5eb30f30cac9df47eca84ad40e24a514e3be2eda2b3a"),
    266:("tw266-wire.CRgCFSkf","b76d8453e6ff85a7fbcdd6e235b7cfaeb57db94dcb598ee9d5d94ac22109dcdb"),
    267:("tw267-wire.B5sTNscQ","b3f38bd88462ce400d97a1d9cdb0d33e97a3021e26f5afd381740482b2ebf07a"),
}
BODIES={
    32:("tw-q32-r1-a.DsaJ6V0O","37cc1423acf61621b01a83233c548c5682722c0f98efef93eb7a18d2c3753af9"),
    64:("tw-q64-r1-a.xQTlIuvM","c4b0f2b21bb582166a73e00c3624ca1e1444e8d30f60cb98e119ab5cfe302bf5"),
}


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def inspect(root,number,k,original):
    results=read(root/"result.json")[str(k)]
    check(len(results["runs"])==12,"batches")
    stats=[]
    for j,r in enumerate(results["runs"]):
        path=root/f"wire-{k}-{j:02}.json"
        check(digest(path)==r["sha256"],"change")
        data=read(path)
        a,b=data["traces"],data["receipts"]
        check(len(a)==len(b)==len({t["tid"] for t in a})==32,"concurrency")
        if number==267:
            check(verify(a,list(range(32)),b,data["release"])==r["write_ns"],"final candidate")
        check(sorted(x["rank"] for x in b)==list(range(32)),"response ranks")
        last=max(x["prefix"] for x in a)
        for i,(x,y) in enumerate(zip(a,b,strict=True)):
            check((x["body"],x["size"])==original[i] and y["request_sha256"]==x["body"]
                  and x["key"]==i==y["key"] and 0<x["buffer"]<=16384 and
                  data["release"]<=y["submit_ns"]<=x["start"]<=x["begin"]<x["prefix"]<=last
                  <=x["suffix"]<x["end"]<=y["done_ns"] and x["begin"]<=y["start"]<=y["complete"]
                  <=y["done_ns"],"client/receiver")
            last=x["end"]
            if number<267:
                check(x["size"]-x["prefix_bytes"]==131072,"early tail")
            if number>=266:
                check(x["start"]<=x["accepted"]<=x["begin"] and 0<x["mss"]<=1448,"handshake")
        moved=sum(y["key"]!=y["rank"] for y in b)
        margin=min(y["complete"] for y in b)-max(y["start"] for y in b)
        elapsed=last-data["release"]
        check((moved,margin,elapsed)==(r["moved"],r["margin_ns"],r["write_ns"]),"summary")
        stats.append((moved,margin,elapsed))
    eligible=all(m==0 and gap>0 for m,gap,_ in stats)
    check(results["eligible"]==eligible,"qualification")
    return dict(eligible=eligible,ordered=sum(m==0 for m,_,_ in stats),
                overlap=sum(gap>0 for _,gap,_ in stats),
                write_ns=[min(x[-1] for x in stats),max(x[-1] for x in stats)],
                min_margin_ns=min(x[1] for x in stats),max_moved=max(x[0] for x in stats))


def audit(local,e2e):
    bodies={}
    for k,(job,pin) in BODIES.items():
        src=e2e/job
        check(digest(src/"SHA256SUMS")==pin,"origin")
        sp.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=src,check=True)
        items=[]
        for i in range(32):
            path=src/"native/client"/f"request-{i:02}"/"request.json"
            check(digest(path)==read(path.parent/"receipt.json")["request_sha256"] and
                  len(read(path)["prompt"])==k*1024,"source")
            items.append((digest(path),path.stat().st_size))
        bodies[k]=items
    report={}
    for index,(job,pin) in JOBS.items():
        root=local/job
        check(digest(root/"evidence.sha256")==pin,"pin")
        for manifest in ("evidence.sha256","launch.sha256"):
            sp.run(["sha256sum","--quiet","-c",manifest],cwd=root,check=True)
        report[index]=dict(source=digest(root/"launch.sha256"),wire=digest(root/"result.json"),
                           profiles={k:inspect(root,index,k,x) for k,x in bodies.items()})
    return dict(report=report,model=False,formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(audit(*map(Path,sys.argv[1:])),sort_keys=True))
