"""Summarize closed device24/strict24 reports without raw model values.

All first positions are zero-based. 'both' tests the presence of effects on a
rank-segment, not whether the same scalar moved under both interventions.
"""
from pathlib import Path
from hashlib import sha256
import json

EXPECTED={"tw24-e3-strict.json":"f7db983f30f17ca1fe02c18ac68a099ab614ec512c952b05afbdc0f3dc126515",
          "tw24-e3-audit.json":"c2c200f23ba74d3fe8d3c79153f8a00d9c605e2b52ebedd5821130febfe316df"}


def read(name):
    raw=Path(name).read_bytes()
    if sha256(raw).hexdigest()!=EXPECTED[name]:
        raise ValueError("unverified report "+name)
    return json.loads(raw)


def summarize(s,d):
    result=dict(counts=s["counts"],first=s["first_strict"],summary=d["summary"],
                effects=[],earliest={},tail={},changes={})
    if len(s["rows"])!=len(d["rows"]) or not s["reproduced_both"]:
        raise ValueError("coverage")
    for t,r in zip(s["rows"],d["rows"]):
        k,rank,start=t["key"],t["rank"],t["start"]
        if (r["key"],r["rank"],r["start"])!=(k,rank,start):
            raise ValueError("alignment")
        if t["strict_sufficient"]:
            result["effects"].append([k,rank,start,t["effects"]])
        if "tail" in t:
            result["tail"][rank]={"qualified":t["tail"]["qualified"],**{
                a:r["tail"][a] for a in ("qkvz","reproduce_R_output","reproduce_R_state")}}
        c=r["changes"]
        if c["observed"]["values"]:
            if not t["projection_qualified"]:
                raise ValueError("unqualified projection")
            p,j=c["observed"]["first"]
            entry=[p+start,rank,j,start]
            result["earliest"][k]=min(result["earliest"].get(k,entry),entry)
            a=result["changes"].setdefault(
                k,dict(segments=0,values=0,offset=0,width=0,both=0,neither=0))
            left=bool(c["offset_only"]["values"])
            width=bool(c["width_only"]["values"])
            a["segments"]+=1
            a["offset"]+=left
            a["width"]+=width
            a["both"]+=left and width
            a["neither"]+=not left and not width
            a["values"]+=c["observed"]["values"]
    return result


if __name__=="__main__":
    print(json.dumps(summarize(*(read(name) for name in EXPECTED)),sort_keys=True))
