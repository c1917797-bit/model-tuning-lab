"""Identify the first unequal position for each of the three free runs, without exporting tokens."""
from itertools import zip_longest
import json
from pathlib import Path
import sys
from q64_audit import check, digest, read

AUDIT="fd94ac2c521239787219784c5c371470fc5b8fc8134fc1731e4d38aa943c6a0b"


def first(a,b):
    # A missing suffix counts at the first missing position.
    missing=object()
    return next((i for i,(x,y) in enumerate(zip_longest(a,b,fillvalue=missing),1) if x!=y),None)


def positions(n):
    receipt=n/"tw197-aa.Nn6JtvST/audit197.json"
    check(digest(receipt)==AUDIT,"repeat")
    r=read(receipt)
    job=n/"tw180-release.PXYluumt/32/part-071"
    d=n/"tw196-burst.ZHouOUAY/audit196.json"
    check(digest(job/"results.sha256")==r["reference"] and digest(d)==r["trial"],"reference")
    roots=[n/read(job/"A.score.json")["owner"]/"native",n/read(d)["owner"]/"candidate",n/r["owner"]/"native"]
    rows=[]
    for packet in r["packets"]:
        base=packet["start"]
        paths=[root/("batch-%05d"%base) for root in roots]
        check(len({digest(p/"REQUEST.json") for p in paths})==1,"request")
        arms=[read(p/"RESPONSE.json")["choices"] for p in paths]
        check(all(len(x)==32 for x in arms),"length")
        for i,triple in enumerate(zip(*arms,strict=True)):
            check(all(x["index"]==i for x in triple),"order")
            a,b,c=(x["token_ids"] for x in triple)
            if a==b==c:
                continue
            rows.append(dict(ordinal=base+i,ad=first(a,b),aa=first(a,c),dc=first(b,c)))
    for field,want in (("ad",read(d)["versus_AB"][0]["different"]),
                       ("aa",r["same_native_changes"]),("dc",r["repeat_vs_D"])):
        check([x["ordinal"] for x in rows if x[field]]==want,"comparison")
    return rows


if __name__=="__main__":
    print(json.dumps(positions(Path(sys.argv[1])),sort_keys=True))
