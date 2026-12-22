"""Audit step 824 replay against MAIN after reconnect."""
from pathlib import Path
import json
from statistics import median
import subprocess
import sys
import fia37 as f
from receipts33 import check, digest, read, verify

BOOT="c8932133-701b-41a3-85ff-80c7036e788c"
SOURCE="219037bc4ef32b0d68bd6c5395b59a8919bfb3034d81e3e994494e0770c3117f"


def scan(run, rank):
    r = run.parent.parent
    slug = "fa"+str(rank)+"x37"
    tag = "tw30-"+slug
    owners = list(r.glob(tag+".*"))
    admitted = [p for p in (r/".main-state").glob("single-"+tag+".*")
                if (p/"admission.json").is_file()]
    check(len(owners)==len(admitted)==1,"one admitted owner")
    owner=owners[0]
    sub=run/(tag+".evidence")
    rc=int((owner/"exit_code").read_text())
    check(rc in (0,2),"worker error")
    item=dict(slug=slug,card=rank+2,budget=470,owner=owner.name,admission=admitted[0].name,
              audit_return=rc,manifest=digest(owner/"SHA256SUMS"),hash=digest(sub),
              result=digest(owner/"fia37.json"))
    check(verify(r,run,BOOT,item)==item["admission"],"scheduler identity")
    for path in (sub,owner/"SHA256SUMS"):
        subprocess.run(["sha256sum","--quiet","-c",str(path)],check=True,cwd=owner)
    doc=read(owner/"fia37.json")
    check(doc["rank"]==rank and doc["source"]==SOURCE and f.source()==SOURCE,
          "source or rank")
    result=f.audit(doc)
    check(int(not result["exact"])*2==rc,"numerical exit")
    return item,result


def report(rows):
    check(len(rows)==4 and [d["card"] for d,r in rows]==list(range(2,6)), "physical cards")
    entries,stats=zip(*rows)
    counts={arm:{k:sum(r["counts"][arm][k] for r in stats)
                 for k in ("different_calls","different_measured","changed_words","changed_slot11")}
            for arm in f.ARMS}
    return dict(single_receipts=entries,counts=counts,ranks=stats,
                first_recovered=sum(r["first_recovered"] for r in stats),
                first_corrupted=sum(r["first_corrupted"] for r in stats),
                guard_live_exact=all(r["guard_live_exact"] for r in stats),
                rejected=sum(len(r["rejects"]) for r in stats),
                calls=sum(r["calls"] for r in stats),
                median_rank_extra_us=median(r["timing"]["paired_extra_us"] for r in stats),
                formal=False,numerical_approval=False,fix_proven=False)


if __name__=="__main__":
    run=Path(sys.argv[1]).resolve(strict=True)
    data=report([scan(run,i) for i in range(4)])
    if len(sys.argv)>2:
        expected=read(Path(sys.argv[2]))["paper37"]["fia"]
        check(all(expected[k]==json.loads(json.dumps(v)) for k,v in data.items()),
              "changed replay results")
    print(json.dumps(data,sort_keys=True,allow_nan=False))
