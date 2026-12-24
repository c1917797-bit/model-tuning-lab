"""Recreate the ordered MMLU packet hashes on yyp, without loading the model."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

from read170 import JOB, KEY, require

EXPECTED = "99c548a9c4e5a57740829b05753be9bb5cc65f155387c73c60e7e6dfb829fe45"


def packet_digest(packets):
    return sha256(json.dumps(packets).encode()).hexdigest()


def generate(job,k):
    require(job.name==JOB and job.resolve(strict=True)==job and k in (32,64),"catalog job")
    require(sha256((job/"launch.sha256").read_bytes()).hexdigest()==KEY,"manifest")
    sys.path.insert(0,str(job))
    import batch170 as batch
    batch.guard(KEY)
    records=batch.r.check(batch.CODE,k)
    series=batch.series
    with ExitStack() as stack:
        if k==32:
            import full151 as dep
            bundle=dep.setup()
            for mod,field,value in [(series.s,"make",dep.deploy.make),(series.s,"MEASURE",dep.deploy.S26),
                                    (series,"SMOKE",dep.SMOKE)]:
                stack.enter_context(patch.object(mod,field,value))
        else:
            bundle=series.catalog_for(batch.q.D)
        lengths=[]
        packets=[]
        for i,stop in batch.ranges():
            rows=[]
            for j in range(i,stop):
                t,data=series.selected(bundle,j)
                plan=dep.plan(t,data) if k==32 else series.plan(t,data)
                require(records[j]["index"]==j and records[j]["plan"]==plan,"frozen plan")
                rows.extend(data[6])
            for _,group,body in batch.groups((*data[:6],rows,i)):
                for row,req,_ in group:
                    require(row["ordinal"]==1483+len(lengths) and row["task"]=="MMLU","order")
                    lengths.append(len(req["prompt"]))
                packets.append(data[2].C.digest(body))
        require(len(lengths)==14042 and len(packets)==439 and sum(lengths)==10162972
                and max(lengths)+2048<=33280 and packet_digest(packets)==EXPECTED,"catalog drift")
        return packets


if __name__=="__main__":
    print(json.dumps(generate(Path(sys.argv[1]),int(sys.argv[2]))))
