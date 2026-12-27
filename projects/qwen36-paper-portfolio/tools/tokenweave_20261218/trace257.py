"""Bind all seven MMLU first-line regressions and two free trials to raw HTTP on yyp."""
from pathlib import Path
from hashlib import sha256
import sys
import json

from cross213 import rows, manifest, check, digest, read, first_diff, OLD, FINAL


EXTRA = {
    "S254": ("tw254-fifo.ikkbCwnz", "b760350d67caed20c43cba64b860a2227ef5885cfae1043e85acb0d0ebe6ff28"),
    "S256": ("tw256-fifo.YUjpygfV", "9311e57cc0ca11b28b9e22d19c37e8e6da20419d7d7f871d97ed7384e46ab6d6"),
}


def witness(root, score):
    frames, table = rows(root)
    check(list(table)==[s["ordinal"] for s in score],"ordinals")
    for s in score:
        ids,why=table[s["ordinal"]]
        check(sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()==s["ids"] and
              why==s["finish"],"score")
    return frames, table


def view(item, idx, baseline):
    frames, table=item
    frame=next(f for f in reversed(frames) if f["first"]<=idx)
    seq,stop=table[idx]
    return dict(pos=first_diff(baseline,seq),length=len(seq),stop=stop,
                wave=[s[0] for s in frame["prefill"]],offset=idx-frame["first"],
                first_steps=frame["steps"][:3],gap=frame["gap"])


def audit(l,rev):
    old=l.parent/OLD
    check(digest(rev)==FINAL,"final")
    output=[]
    for k,ref in read(rev)["profiles"].items():
        for i,pin in zip(ref["indices"],ref["receipts"],strict=True):
            job=(l/"tw200-fill.Sf0MITCl" if i<20 else
                 old/"tw180-release.PXYluumt" if i<=95 else l/"tw195-resume.4gXHL2fW")
            part=job/k/f"part-{i:03d}"
            a,b=[read(part/(arm+".score.json")) for arm in "AB"]
            check(manifest(part,[a["owner"],b["owner"]])==pin,"pair")
            lost=[x["ordinal"] for x,y in zip(a["scored"],b["scored"],strict=True)
                  if x["correct"] and not y["correct"]]
            if not lost:
                continue
            data={"A":witness((old if i<20 else job.parent)/a["owner"]/"native",a["scored"]),
                  "B":witness(job.parent/b["owner"]/"candidate",b["scored"])}
            targets=set(lost)
            if i==122 and k=="32":
                for tag,(loc,expected) in EXTRA.items():
                    path=l/loc/"result122.json"
                    check(digest(path)==expected,"trial")
                    rec=read(path)
                    check(rec["index"]==i and rec["profile"]==int(k) and rec["reference"]==pin,"A")
                    owner=l/rec["owner"]
                    check(rec["manifest"]==digest(owner/"candidate.sha256"),"trial tree")
                    data[tag]=rows(owner/"candidate")
                    targets.update(rec["versus_AB"][0]["frozen_lost"])
                    check(sorted(j for j in data[tag][1] if data[tag][1][j][0]!=data["A"][1][j][0])
                          ==rec["versus_AB"][0]["different"],"trial streams")
            check(len({tuple(x["request"] for x in frames) for frames,_ in data.values()})==1,"requests")
            for j in sorted(targets):
                output.append(dict(k=int(k),index=i,ordinal=j,original_loss=j in lost,
                       detail={tag:view(item,j,data["A"][1][j][0]) for tag,item in data.items()}))
    check(sum(r["original_loss"] for r in output)==7,"loss coverage")
    return dict(cases=output,formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(audit(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
