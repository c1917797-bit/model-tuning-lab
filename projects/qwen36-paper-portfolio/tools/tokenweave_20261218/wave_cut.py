"""Locate the first measured layout and sampled-result difference in an audited wave."""
import argparse
import hashlib
import json
from pathlib import Path
from q64_audit import check, digest, read


def trace(root, summary, length):
    path=root/summary["owner"]
    check(path.name==summary["owner"] and path.parent==root and not path.is_symlink(), "owner")
    file=path/("Bobs" if summary.get("weave") else "Aobs")/"q38_observe"/"sample-0.jsonl"
    data=file.read_bytes()
    check(hashlib.sha256(data).hexdigest()==summary["trace_sha256"][file.name], "trace drift")
    header,*rows=[json.loads(line) for line in data.splitlines()]
    check(header["length"]==length and header["rank"]==0 and rows and
          all(r["step"]==i and r["rank"]==0 for i,r in enumerate(rows,1)), "rank or continuity")
    check(hashlib.sha256(json.dumps([r["rows"] for r in rows],separators=(",",":")).encode()).hexdigest()
          ==summary["layout_sha256"], "layout identity")
    return rows


def geometry(frame,length):
    pre=[q for _,s,q,d in frame if s<length]
    dec=[q for _,s,q,d in frame if s>=length]
    return dict(prefill=len(pre),context_rows=sum(pre),decode=len(dec),decode_rows=sum(dec),
                started=sum(s==0 for _,s,_,_ in frame))


def cut(a,b,length,steps):
    offsets=[len(z)-m for z,m in zip((a,b),steps)]
    check(min(offsets)>0 and min(steps)>0, "missing measured or warmup")
    x,y=[z[p:] for z,p in zip((a,b),offsets)]
    def first(field):
        for i,(l,r) in enumerate(zip(x,y),1):
            if l[field]!=r[field]:
                return i
        return None if len(x)==len(y) else 1+min(len(x),len(y))
    i=first("rows")
    j=first("results")
    result=dict(warmup_steps=offsets,measured_steps=steps,first_layout=i,first_sample_record=j,
                prior_aligned_steps=min(v for v in (i,j,min(steps)+1) if v is not None)-1)
    if i and i<=min(steps):
        l,r=x[i-1]["rows"],y[i-1]["rows"]
        result.update(at_first_layout=[geometry(z,length) for z in (l,r)],
                      common_members=len({row[0] for row in l}&{row[0] for row in r}),
                      same_member_order=[row[0] for row in l]==[row[0] for row in r])
    return result


def audit(root,report,pin):
    check(digest(report)==pin,"unbound report")
    doc=read(report)
    check(doc["server_admission_changed"] is True and doc["formal_performance"] is False
          and doc["bs"]==32 and doc["output"]==512 and doc["length"] in (32768,65536), "scope")
    arms=[doc[k] for k in ("Aobs","Bobs")]
    a,b=[trace(root,arm,doc["length"]) for arm in arms]
    result=cut(a,b,doc["length"],[arm["measured_steps"] for arm in arms])
    return dict(report_sha256=pin,same_enqueue=doc["comparison"]["same_actual_enqueue_order"],
                exact=doc["comparison"]["measured_exact"],measured=result,causal_attribution=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("sha256")
    a=p.parse_args()
    print(json.dumps(audit(a.root,a.report,a.sha256),sort_keys=True))
