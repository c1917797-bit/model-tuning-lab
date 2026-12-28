"""First divergence where ALL THREE full native answers previously agreed.

Must use a closed, previously verified B' pair. The optional fourth native
comparison uses only the new independent content order control. No raw IDs leave
the process, and results are never used by the server.
"""
from pathlib import Path
import json
import sys


def analyze(root,k,include_control):
    sys.path.insert(0,str(root/"content368"))
    import canonical368 as c
    j=c.job
    check=c.require
    r=j.base.load()
    from positions176 import changes,locate
    order=r.n.order174
    rows=c.prior(r,k)
    def stream(rec,which):
        folder=root/rec["owner"]/which
        check(folder.resolve(strict=True)==folder and folder.parent.parent==root and
              r.read(folder.parent/"exit_code")==0 and r.q.runner.tree(folder)==rec["tree"],
              "check service")
        return order.packets(folder,k,rec["client"])
    b,b2=(stream(row,"candidate") for row in rows)
    check(r.n.outcome(b,b2)==rows[1]["self"],"self")
    group=[j.frozen(r,k,i) for i in (1,2,3)]
    def ids(s,key):
        return s["rows"][key]["ids"]
    keys=[key for key in b["order"] if all(ids(group[0],key)==ids(a,key) for a in group)]
    check(len(keys)=={32:19,64:3}[k],"unanimous")
    details={m["key"]:m for m in changes(group[0],b)["changes"] if m["key"] in keys}
    ctrl=None
    if include_control:
        path=c.HERE/f"c{k}.json"
        data=r.read(path)
        check(data==r.read(path.with_suffix(".readback")) and data["profile"]==k and
              data["verified"]==34 and not data["free"] and not data["formal"],"control")
        owner=root/data["native_owner"]
        folder=owner/"native"
        check(owner.resolve(strict=True)==owner and owner.parent==root and
              c.digest(owner/"SHA256SUMS")==data["manifest"] and
              r.read(owner/"exit_code")==0 and
              (owner/"stdout.log").read_text().splitlines().count("CONTROL_TREE "+r.q.runner.tree(folder))==1,
              "native service")
        ctrl=order.packets(folder,k,c.digest(folder/"client"/"CLIENT_RESULT.json"))
        for i,branch in enumerate((b,b2)):
            comp=r.n.outcome(ctrl,branch)
            check(all(v==data["compared_to_b"][i][x] for x,v in comp.items()),"control comparisons")
    rows=[]
    for key in sorted(details):
        pos=details[key]["position"]
        def context(x):
            loc=locate(x,key,pos)
            return [x["order"].index(key)+1,loc["step"],loc["rows"],loc["mixed"]]
        info=dict(key=key,position=pos,A=[context(a) for a in group],candidate=context(b))
        if ctrl is not None:
            info.update(control=context(ctrl),control_equals_candidate=ids(ctrl,key)==ids(b,key),
                        control_equals_A=ids(ctrl,key)==ids(group[0],key))
        rows.append(info)
    return dict(profile=k,unanimous=len(keys),differences=rows,control=include_control,
                context_fields=["first_http_rank","step","rows","mixed"],worker_layout_observed=False)


if __name__=="__main__":
    root,k,scope=sys.argv[1:]
    if int(k) not in (32,64) or scope not in ("pair","with-control"):
        raise ValueError("expected 32/64 and pair/with-control")
    print(json.dumps(analyze(Path(root).resolve(strict=True),int(k),scope=="with-control"),
                     sort_keys=True,allow_nan=False))
