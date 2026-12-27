"""Read the A requests once. No model or answers are used to choose the FIFO split."""
from collections import Counter
import json
from pathlib import Path
import sys

from capacity223 import OLD, STAGES, FINAL, check, digest, manifest, read
from fifo254 import cut


def inspect(root, review):
    check(digest(review)==FINAL, "full review")
    summary={}
    for k,ref in read(review)["profiles"].items():
        old=root.parent/OLD
        check(ref["indices"]==list(STAGES), "order")
        waves=Counter()
        focus=[]
        for i,pin in zip(STAGES,ref["receipts"],strict=True):
            job=(root/"tw200-fill.Sf0MITCl" if i<20 else
                 old/"tw180-release.PXYluumt" if i<=95 else root/"tw195-resume.4gXHL2fW")
            part=job/k/f"part-{i:03d}"
            a,b=[read(part/(arm+".score.json")) for arm in "AB"]
            check(manifest(part,[a["owner"],b["owner"]])==pin,"manifest")
            native=(old if i<20 else job.parent)/a["owner"]/"native"
            candidate=job.parent/b["owner"]/"candidate"
            start=0
            for file in sorted(native.glob("batch-*/REQUEST.json")):
                check(digest(file)==digest(candidate/file.parent.name/file.name), "A/B request")
                sizes=[len(p) for p in read(file)["prompt"]]
                n=cut(sizes[1:]) if 0<sizes[0]<896 else None
                flag="potential" if n is not None else "unchanged_tail"
                end=start+len(sizes)
                waves[flag+"_packets"]+=1
                waves[flag+"_items"]+=len(sizes)
                for x,y in zip(a["scored"][start:end], b["scored"][start:end],strict=True):
                    check(x["ordinal"]==y["ordinal"],"order")
                    waves[flag+"_lost"]+=int(x["correct"] and not y["correct"])
                    waves[flag+"_already_exact"]+=int(x["ids"]==y["ids"])
                if i in (71,122):
                    focus.append(dict(shard=i,rows=sum(sizes[1:]),size=len(sizes),decision=n))
                start=end
            check(start==len(a["scored"])==len(b["scored"]),"inputs")
        check(waves["potential_items"]+waves["unchanged_tail_items"]==14042 and
              waves["potential_packets"]+waves["unchanged_tail_packets"]==439 and
              waves["potential_lost"]+waves["unchanged_tail_lost"]==len(ref["frozen"]["lost"]),"coverage")
        summary[k]=dict(counts=waves,focus=focus)
    return dict(assumes_all_present=True,tail_only=True,results=summary,
                timing=False,lossless=False,accepted=False)


if __name__=="__main__":
    print(json.dumps(inspect(*map(Path,sys.argv[1:])),sort_keys=True))
