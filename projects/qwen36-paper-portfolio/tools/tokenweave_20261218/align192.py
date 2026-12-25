"""Independent offline audit of sealed S180 pairs. Never change live observer files."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import cohort189
import shapes188
from q64_audit import check, digest, read
from roll187 import snapshot
from wave183 import partition


def compatible(rows, packets, barrier):
    """Bound whole-block reuse and retain S183's final partition checks.

    A new packet starts at a prefill-only step. At a given aggregate volume,
    all prior paths have the same possible continuations. Keep multiplicity
    capped at two so that a later merge can never hide ambiguity.
    """
    boundaries=set()
    total=0
    for j,(step,n,c,d,g) in enumerate(rows):
        check(j==step and 1<=n+d<=32 and bool(n)==bool(c) and d<=g<=2*d,"geometry")
        if n and not d:
            boundaries.add(total)
        total+=c
    check(rows and rows[-1][1:]==(1,barrier,0,0) and barrier>0 and packets,"barrier")
    states={0:(1,[])}
    seen=set()
    totals=[]
    for prompts in packets:
        amount=sum(map(len,prompts))
        totals.append(amount)
        # A prompt can share multiple full blocks, even with other prompts
        # submitted in this list. Include all earlier positions as a ceiling.
        # At least one suffix token must still be computed. For each distinct
        # prefix, at most occurrences minus one are reusable from a cold start.
        reuse=0
        for p in prompts:
            for length in range(896,len(p),896):
                prefix=tuple(p[:length])
                reuse+=int(prefix in seen)
                seen.add(prefix)
        new={}
        for start,(count,path) in states.items():
            for i in range(reuse+1):
                size=amount-896*i
                end=start+size
                if size<=0 or end not in boundaries:
                    continue
                previous=new.get(end,(0,None))[0]
                new[end]=(min(2,count+previous),path+[size])
        states=new
    count,volumes=states.get(total-barrier,(0,None))
    check(count==1,"no unique packet alignment")
    groups=partition(rows,volumes,barrier)
    return groups,[a-b for a,b in zip(totals,volumes,strict=True)]


def retirement(rows,packets,barrier,body):
    # The unscored request repeats the first prompt. Only accept the logged
    # final step when either the entire prompt or one block less was computed.
    check(rows and packets and packets[0] and body["prompt"]==[packets[0][0]]
          and body["max_tokens"]==1 and body["ignore_eos"] is True
          and barrier==len(packets[0][0]),"unexpected retirement request")
    n,c,d,g=rows[-1][1:]
    check((n,d,g)==(1,0,0) and c>0 and barrier-c in (0,896),"unexplained retirement gap")
    return compatible(rows,packets,c)


def geometry(root):
    body=read(root/"retirement-barrier"/"REQUEST.json")
    def align(rows,packets,barrier):
        return retirement(rows,packets,barrier,body)
    with patch.object(shapes188,"compatible",align):
        return shapes188.geometry(root)


def replay(job, catalog, watch, dest, through):
    check(not dest.exists() and dest.parent.resolve(strict=True)==job.parent,"new sibling required")
    dest.mkdir(mode=0o700)
    for k in (32,64):
        packets=read(catalog/f"map{k}.json")
        snap=snapshot(job,packets,k,through)
        build=snap["builds"][-1]
        check(build["version"]=="0.2.0","build")
        counts={key:[0,0] for key in ("same","different","unknown")}
        resolved=[]
        unresolved=[]
        proofs=[]
        for i,pin in zip(build["indices"],build["receipts"],strict=True):
            name=f"q{k}-{i:03d}"
            base=dest/name
            old=read(watch/(name+".result.json"))
            old_file=watch/(name+".shapes.json")
            before=read(old_file)
            check(old["receipt"]==before["receipt"]==pin and old["shapes_sha"]==digest(old_file),"receipt")
            with patch.object(cohort189,"geometry",geometry):
                cohort189.inspect(job,packets,k,i,base)
            now=read(dest/(name+".result.json"))
            after=read(dest/(name+".shapes.json"))
            check(after["logs"]==before["logs"] and now["receipt"]==pin,"sources")
            for key in ("geometry","shapes_sha"):
                old.pop(key)
            check(old=={key:value for key,value in now.items() if key not in ("geometry","shapes_sha")},"answers")
            if before["parts"] is not None:
                check(before==after,"previous alignment changed")
            elif after["parts"] is not None:
                resolved.append(i)
            if after["parts"] is None:
                unresolved.append(i)
                counts["unknown"][0]+=now["count"]
            else:
                for group in after["parts"]:
                    counts["same" if group["prefill_equal"] else "different"][0]+=group["count"]
            for key in counts:
                counts[key][1]+=len(now["geometry"][key])
            proofs.append(digest(dest/(name+".result.json")))
        check(sum(n for n,_ in counts.values())==build["count"] and
              sum(d for _,d in counts.values())==build["count"]-build["exact"],"denominator")
        out=dict(profile=k,through=through,rows_and_changes=counts,resolved=resolved,
                 unresolved=unresolved,proofs=proofs,lossless=False)
        cohort189.write(dest/f"summary{k}.json",out)
        print(k,counts,resolved,unresolved,digest(dest/f"summary{k}.json"),flush=True)


if __name__=="__main__":
    job,catalog,watch,dest,limit=sys.argv[1:]
    replay(Path(job),Path(catalog),Path(watch),Path(dest),int(limit))
