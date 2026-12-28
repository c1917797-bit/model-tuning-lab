"""Applicability of the short cold head before either #122 loss. No generated text used."""
from collections import OrderedDict
import json
from pathlib import Path
import sys
from impact305 import FINAL, check, digest, manifest, read, eligible, same_head, batch_rows


def inspect(l, review):
    check(digest(review)==FINAL,"sealed MMLU")
    result={}
    for k,ref in read(review)["profiles"].items():
        job=l/"tw195-resume.4gXHL2fW"
        part=job/k/"part-122"
        a,b=[read(part/(arm+".score.json")) for arm in "AB"]
        pin=ref["receipts"][ref["indices"].index(122)]
        check(manifest(part,[a["owner"],b["owner"]])==pin,"scores")
        native=l/a["owner"]/"native"
        plugin=l/b["owner"]/"candidate"
        x=batch_rows(native,122,a["scored"])
        y=batch_rows(plugin,122,b["scored"])
        history=OrderedDict()
        packets=[]
        for p,q in zip(x,y,strict=True):
            file=native/f"batch-{p[0]:05d}"/"REQUEST.json"
            check(p[0]==q[0] and digest(file)==p[1]==q[1],"packet")
            prompts=read(file)["prompt"]
            warm=eligible(history,prompts)
            shared=same_head(prompts)
            packets.append(dict(first=p[0],count=len(prompts),warm=warm,shared=shared,
                                head_lengths=list(map(len,prompts[:2])),cold_possible=shared and not warm,
                                native=[z[0] for z in p[2]],old=[z[0] for z in q[2]]))
        check(len(packets)==3 and packets[1]["first"]==15467,"coverage")
        result[k]=dict(packets=packets,source=pin)
    return dict(profiles=result,reference=FINAL,observed_activation=False,actual_arrival_known=False,
                inferred=True,formal=False)


if __name__=="__main__":
    print(json.dumps(inspect(*map(Path,sys.argv[1:])),sort_keys=True))
