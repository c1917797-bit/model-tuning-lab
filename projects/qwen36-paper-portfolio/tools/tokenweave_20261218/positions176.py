"""Localize a free ID change in validated MTP1 packets. Never infer a hidden state."""
import json
from pathlib import Path
import sys
import order174 as o
import score157
from q64_audit import check, read, digest, closed


def locate(stream,key,pos):
    widths=stream["rows"][key]["widths"]
    check(sum(widths)==512 and widths[0]==1 and set(widths)<={1,2} and 1<=pos<=512,"packet")
    start=stream["start"][key]
    n=0
    for i,w in enumerate(widths):
        if pos<=n+w:
            f=stream["frames"][start+i]
            return dict(step=start+i+1,packet=i+1,column=pos-n,width=w,
                        mixed=bool(f[0] and f[2]),rows=f[1]+f[3])
        n+=w


def changes(a,b):
    v=o.compare(a,b)
    out=[]
    for row in v["different"]:
        key,pos=row["key"],row["position"]
        x,y=[locate(r,key,pos) for r in (a,b)]
        z=o.difference(a["rows"][key]["widths"],b["rows"][key]["widths"])
        out.append(dict(**row,native=x,candidate=y,first_width_change=z,
                        earlier_width_change=z is not None and z<min(x["packet"],y["packet"])))
    return dict(order_hypothesis_only=True,matched=v["matched"],first_frame_change=v["first_geometry_delta"],
                changes=out,formal=False)


def analyze(d,job,k,pin):
    rec=job/f"result-{k}.json"
    check(digest(rec)==pin,"source")
    b=read(rec)
    owner=job.parent/b["owner"]
    check(owner.resolve()==owner and owner.parent==job.parent and
          release_matches(owner,b,k),"release")
    closed(owner)
    t=score157.context(d,k)
    a,_=score157.historical(t,"A")
    check(a["owner"]==b["native"],"native")
    x=o.packets(d.parent/a["owner"]/"native",k,a["client_sha256"])
    y=o.packets(owner/"candidate",k,b["client"])
    out=changes(x,y)
    check(out["matched"]==b["vs_native"]["measured_exact"] and
          [{"key":m["key"],"first_difference":m["position"]} for m in out["changes"]]
          ==b["vs_native"]["first_differences"],"first changes")
    return dict(out,profile=k,result=pin)


def release_matches(owner,b,k):
    import long174
    return (b["profile"]==k and b["diagnostic_only"] and not b["formal"] and
            b["wheel"]==long174.WHEEL and digest(owner/"SHA256SUMS")==b["manifest"])


if __name__=="__main__":
    d,job,k,pin=sys.argv[1:]
    print(json.dumps(analyze(Path(d),Path(job),int(k),pin),sort_keys=True))
