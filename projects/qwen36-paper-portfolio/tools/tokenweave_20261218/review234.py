"""Audit 64K client transport trials against the independent portable SSE reader."""
import json
from pathlib import Path
import sys
import tempfile
from review230 import bench,read,digest,check,read_arm

JOB="tw202-pairs.split234.RStI4PXv"
PIN="689c045820e32d0699054c563a5fef60e170600976eb4f08ca8131bc041f92a6"


def inspect(e,mode="split"):
    if mode=="bounded":
        job=e/"tw202-pairs.bound235.mTmLt88T"
        pin="44657b4c84fc82e6955dd76fd12fa7e508a6de74a2c94a196ab96a06566ad2fe"
        claim="tw235-claim.json"
        second="bound235-64-a2-mtmlt88t.json"
    else:
        check(mode=="split","transport")
        job=e/JOB
        pin=PIN
        claim="tw234-claim.json"
        second="split234-64-a2-rsti4pxv.json"
    check(digest(job/"launch.sha256")==pin and read(job/"identity.json")==read(e/claim)
          and not (job/"failure.json").exists(),"series")
    end=read(job/"terminal.json")
    check(end["last"] in ("a2","b1") and not end["formal"] and not end["lossless"],"terminal")
    arms=("a1","a2","b1") if end["last"]=="b1" else ("a1","a2")
    with tempfile.TemporaryDirectory(dir=e,prefix="tw234-local-review.") as d:
        path=Path(d)
        runs=[read_arm(e,64,a,path,folder=job.name,pin=pin,mode=mode) for a in arms]
        check(len({x["response_id"] for _,rows,_ in runs for x in rows})==34*len(arms)
              and all(t[2]==runs[0][2] for t in runs),"independent inputs")
        native=bench.check_pair(path/"a1",path/"a2",native=True)
        out=dict(formal=False,lossless=False,native=native,runs=[x[0] for x in runs])
        x=read(job/second)
        check(native["free_exact_of_32"]==x["comparison"]["matched"]
              and native["repeatable"]==("b1" in arms)
              and (not native["changed_widths"])==x["all_packets"],"native cross-check")
        if "b1" in arms:
            pair=bench.check_pair(path/"a1",path/"b1")
            check(pair["free_exact_of_32"]==end["matched"],"pair")
            out.update(pair=pair)
        return out


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1]),*sys.argv[2:]),sort_keys=True,allow_nan=False))
