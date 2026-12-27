"""Offline readback for the released stages only. Does not submit or retry models."""
import json
from hashlib import sha256
from pathlib import Path
import subprocess as sp
import sys


def check(ok,why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


JOBS={
    268:("tw202-pairs.wire268.PwZ9pxVN","fefd04e9abbdf527bf5c305feb07f1437aa5b26a60d786a10059541628ea48d4","control268.py"),
    270:("tw202-pairs.wire270.lqPwbyCN","2b82dfe334444e5dbedcb39e500eb52c0195cc05b3b5789b46a75ac53da7b3a0","resume270.py"),
    272:("tw272-native.vq7gqyMM","db9d3dfa3617e9a64ddce9cc17a1f572b771aef8e2924dee43c5acfb0e9df8b7","native272.py"),
    275:("tw202-pairs.wire270.M2a891m9","bb8c20cb27f01bc697a1be1eec48fe378c42ec7d9932566d0f2a3e43a24c9c38","resume270.py"),
}


def collect(base):
    e=base/"e2e-48h-20261226T102424Z.2xVT5rEr"
    l=base/"continuation-48h-20261226T090302Z.78m6y5ZG"
    y=base/"continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr/tw142-queue.utN3uESI"
    out={}
    owners=set()
    for stage,(folder,pin,script) in JOBS.items():
        dest=(l if stage==272 else e)/folder
        identity=read(dest/"identity.json")
        check(identity==read(dest.parent/f"tw{stage}-claim.json") and identity["launch"]==pin and
              identity.get("job",identity.get("folder"))==folder and digest(dest/"launch.sha256")==pin,"binding")
        sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=dest,check=True)
        term=read(dest/"terminal.json") if (dest/"terminal.json").is_file() else None
        failure=digest(dest/"failure.json") if (dest/"failure.json").exists() else None
        if stage==270:
            check(failure=="69d6603f761f60560a10b8a9bfcb4928a651e825e672677e821f240b56892f8f"
                  and term is None,"original audit failure")
        else:
            check(not failure and (term is None or
                  (term["formal"] is False and term["lossless"] is False)),"controller")
        events=[json.loads(line) for line in (dest/"queue.log").read_text().splitlines() if line.startswith("{")]
        receipts=[]
        paths=sorted(dest.glob("audit64-*.json" if stage==272 else "wire*-*.json"))
        if stage==270:
            fixed=e/JOBS[275][0]
            check(not paths and digest(fixed/"launch.sha256")==JOBS[275][1],"recovery")
            sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=fixed,check=True)
            paths=[fixed/"reopened.json"]
        for path in paths:
            item=read(path)
            role=path.stem[5:] if stage==272 else path.stem
            extra=[role] if stage==272 else [str(item["profile"]),role]
            if stage==270:
                raw=sp.check_output([sys.executable,"-B","resume275.py","native",JOBS[275][1]],
                                    cwd=fixed,timeout=430)
            else:
                raw=sp.check_output([sys.executable,"-B",str(dest/script),"audit",pin,*extra],
                                    cwd=y if stage==272 else dest,timeout=430)
            check(raw==path.read_bytes() and item["launch"]==pin and item["formal"] is False
                  and item["lossless"] is False,"readback")
            owner=item["owner"]
            check(owner not in owners,"reused service")
            owners.add(owner)
            key=owner.split(".")[0]
            attempts=[event["utc"] for event in events if event["event"]=="main" and
                      event.get("tag","tw-"+event.get("key",""))==key]
            root=dest.parent/owner
            check(read(root/"exit_code")==0,"exit")
            sp.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=root,check=True)
            start=(root/"started_target_clock").read_text().strip()
            end=(root/"ended_target_clock").read_text().strip()
            stop,=[event["utc"] for event in events if event["event"]=="released" and event["owner"]==owner]
            check(attempts and attempts[-1]<=start<=end<=stop,"owner clock")
            if stage==272:
                check(item["rows"]=={"64-116":64,"64-17":96}[role] and
                      len(item["differences"])+item["exact"]==item["rows"],"prefix coverage")
            else:
                check(item["apc"]=={32:516096,64:0}[item["profile"]] and
                      (item["arm"]=="b1")==bool(item["direct"]),"wire profile")
            receipts.append(dict(receipt=path.name,sha256=digest(path),start=start,end=end,
                                 attempts=attempts,release=stop,data=item))
        released={x["owner"] for x in events if x["event"]=="released"}
        check(released=={x["data"]["owner"] for x in receipts},"audit pending")
        if term is not None:
            requested={x.get("tag","tw-"+x.get("key","")) for x in events if x["event"]=="main"}
            check(requested=={owner.split(".")[0] for owner in released},"terminal")
        out[str(stage)]=dict(identity=identity,terminal=term,failure=failure,receipts=receipts)
    return out


if __name__=="__main__":
    print(json.dumps(collect(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
