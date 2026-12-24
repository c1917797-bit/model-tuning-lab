"""Cross-check an HTTP first-token ordering hypothesis, with exact engine and MTP1 streams.

No inferred layout is promoted to a worker observation. No input is reordered.
"""
import json
from pathlib import Path
import sys
import re
import free_compare as fc
import timeline153
import risk138 as rr
from q64_audit import check,read,closed,digest
from drift172 import difference


def reconstruct(rows,frames,uncached):
    keys=fc.KEYS[2:]
    check(len(set(rows[k]["first"] for k in keys))==32,"tied receipts")
    order=sorted(keys,key=lambda k:rows[k]["first"])
    widths={k:rows[k]["widths"] for k in order}
    starts=timeline153.assign(frames,widths,order,length=uncached)
    return dict(order=order,start=starts,frames=frames,rows=rows)


def packets(path,k,client):
    c=path/"client"
    check(digest(c/"CLIENT_RESULT.json")==client,"transport")
    result=read(c/"CLIENT_RESULT.json")
    rows={key:fc.case(c/key,x,k*1024,key in fc.KEYS[2:])
          for key,x in zip(fc.KEYS,result["warmups"]+result["measured"],strict=True)}
    check(len({x["response"] for x in rows.values()})==34 and result["concurrency"]==32,"client")
    lines=(path/"server.stdout").read_text(errors="replace")
    full=[list(map(int,t)) for t in rr.PAT.findall(lines)]
    check([x[0] for x in full]==list(range(len(full))) and len(full)==lines.count("Iteration("),"steps")
    work=k*1024-fc.INPUTS[k*1024][2]
    suffix=0
    for i in range(len(full)-1,-1,-1):
        suffix+=full[i][2]
        if suffix>=32*work:
            break
    check(suffix==32*work and i>0 and full[i][1] and full[i][3]==0 and full[i-1][1]==0,"prefill start")
    return reconstruct(rows,[x[1:] for x in full[i:]],work)


def compare(a,b):
    x,y=a["rows"],b["rows"]
    check(all(x[k]["request"]==y[k]["request"] for k in fc.KEYS),"request bodies")
    first=[]
    for k in fc.KEYS:
        pos=difference(x[k]["ids"],y[k]["ids"])
        if pos is None:
            continue
        check(k in fc.KEYS[2:],"warmup")
        ranks=[r["order"].index(k)+1 for r in (a,b)]
        starts=[r["start"][k]+1 for r in (a,b)]
        first.append(dict(key=k,position=pos,http_ranks=ranks,prefill_end_steps=starts))
    return dict(matched=32-len(first),different=first,first_http_rank_delta=difference(a["order"],b["order"]),
                first_geometry_delta=difference(a["frames"],b["frames"]),steps=[len(a["frames"]),len(b["frames"])],
                same_http_rank=sum(i==j for i,j in zip(a["order"],b["order"],strict=True)))


def analyze(archive,k,job):
    import score157 as score
    t=score.context(archive,k)
    streams=[]
    for a,name in (("A","native"),("B","candidate")):
        stat,_=score.historical(t,a)
        streams.append(packets(archive.parent/stat["owner"]/name,k,stat["client_sha256"]))
    old=compare(*streams)
    result=dict(original=old,profile=k,http_hypothesis_only=True,formal=False)
    if job is not None:
        record=read(job/f"result-{k}.json")
        owner=job.parent/record["owner"]
        closed(owner)
        check(owner.resolve(strict=True)==owner and owner.parent==job.parent
              and digest(owner/"SHA256SUMS")==record["manifest"] and
              record["wheel"]=="044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f" and record["profile"]==k and
              record["diagnostic_only"] and not record["formal"],"identity")
        diag=packets(owner/"candidate",k,record["client"])
        for field,peer in zip(("vs_native","vs_previous"),streams,strict=True):
            comp=compare(peer,diag)
            check(record[field]["measured_exact"]==comp["matched"] and
                  record[field]["first_differences"]==[dict(key=v["key"],first_difference=v["position"])
                      for v in comp["different"]],"response replay")
            result[field]=comp
    return result


if __name__=="__main__":
    d,k,*rest=sys.argv[1:]
    print(json.dumps(analyze(Path(d),int(k),Path(rest[0]) if rest else None),sort_keys=True))
