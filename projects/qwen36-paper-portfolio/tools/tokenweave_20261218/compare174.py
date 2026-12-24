"""Cross-deployment comparison of sealed pilot data without relabeling the matching A."""
import json
from pathlib import Path
import sys
from q64_audit import read
from drift172 import trace,compare
from read170 import require,digest
from wave174 import compare_pilot


def cross(base,folder,receipts):
    pilots=[]
    names=[]
    for k in (32,64):
        proof=receipts/f"{k}.json"
        wave=folder/f"wave{k}.json"
        expected=compare_pilot(base,k,proof)
        require(json.loads(json.dumps(expected))==read(wave),"wave binding")
        new=read(proof)
        pilots.append(digest(wave))
        names.extend([read(base/str(k)/"part-013"/(a+".score.json"))["owner"] for a in "AB"])
        names.append(new["owner"])
    require(len(set(names))==6,"distinct owners")
    data=[trace(base.parent/n/("candidate" if j%3 else "native"),4,bool(j%3)) for j,n in enumerate(names)]
    results=[]
    for rows in zip(*data,strict=True):
        first=rows[0][0]["first"]
        require(all(r[3]==rows[0][3] and r[0]["first"]==first for r in rows),"different request")
        exact=[]
        geometry=[]
        for i,j in [(0,2),(3,5),(2,5),(0,3),(4,5)]:
            x=compare(first,rows[i],rows[j])
            exact.append(32-len(x["differences"]))
            geometry.append(x["first_step_difference"])
        results.append(dict(first=first,exact=exact,first_geometry_difference=geometry,
                            groups=[[e[0] for e in r[0]["prefill"]] for r in rows]))
    return dict(order=["A32","old32","release32","A64","old64","release64"],
                comparisons=["A32-release32","A64-release64","release32-release64","A32-A64","old64-release64"],
                pilots=pilots,waves=results,formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(cross(*map(Path,sys.argv[1:])),allow_nan=False,sort_keys=True))
