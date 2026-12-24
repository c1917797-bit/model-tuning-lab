"""Reconcile native A, released B and independent native C. Only emit statistics."""
import json
from pathlib import Path
import sys
import order174 as o
from q64_audit import check, digest, read, closed
import score157
from positions176 import changes


def compare(a,b,c):
    keys=o.fc.KEYS
    measured=keys[2:]
    check(len(set(keys))==34 and all(set(t["rows"])==set(keys) for t in (a,b,c)),"coverage")
    for k in keys:
        rows=[t["rows"][k] for t in (a,b,c)]
        check(len({x["request"] for x in rows})==1 and
              len({x["cached"] for x in rows})==1 and
              all(len(x["ids"])==sum(x["widths"])==512 for x in rows),"protocol")
    free=changes(a,b)
    alt=changes(a,c)
    native=o.compare(b,c)
    identical=[k for k in measured if b["rows"][k]["ids"]==c["rows"][k]["ids"]]
    widths=[k for k in measured if b["rows"][k]["widths"]==c["rows"][k]["widths"]]
    steps=b["frames"]==c["frames"]
    replayed=sum(x["key"] in identical for x in free["changes"])
    exact=all([len(identical)==32,len(widths)==32,steps,b["order"]==c["order"],
               b["start"]==c["start"],free==alt])
    return dict(native_vs_release=free["matched"],native_vs_control=alt["matched"],
                release_vs_control=native["matched"],same_packet_widths=len(widths),
                full_changed_streams_reproduced=replayed,changed=len(free["changes"]),
                first_change_records_equal=free==alt,same_geometry=steps,
                step_counts=[len(t["frames"]) for t in (a,b,c)],
                matched_tokens=sum(x==y for k in measured for x,y in
                   zip(b["rows"][k]["ids"],c["rows"][k]["ids"],strict=True)),
                same_observed_order=b["order"]==c["order"],response_control_exact=exact,
                formal=False,worker_state_proven=False,free_all_ids_equal=free["matched"]==32)


def verified(folder,k,sha):
    path=folder/f"result-{k}.json"
    check(path.resolve(strict=True)==path and digest(path)==sha,"report")
    rec=read(path)
    owner=folder.parent/rec["owner"]
    check(owner.parent==folder.parent and owner.resolve(strict=True)==owner
          and digest(owner/"SHA256SUMS")==rec["manifest"] and rec["profile"]==k and
          rec["formal"] is False,"owner")
    closed(owner)
    return owner,rec


def audit(d,k,job,control,pin,other):
    from long174 import WHEEL
    b,release=verified(job,k,pin)
    c,shadow=verified(control,k,other)
    check(job.parent==control.parent and release["wheel"]==WHEEL and release["diagnostic_only"]
          and shadow["source"]==pin and shadow["order"]["verified_native_enqueues"]==34
          and shadow["order"]["all_queued_in_dispatch_order"] and shadow["order"]["complete_single_wave"]
          and shadow["order"]["measured_waves"]==[32],"source or admissions")
    t=score157.context(d,k)
    a,_=score157.historical(t,"A")
    check(a["owner"]==release["native"] and len({a["owner"],b.name,c.name})==3,"independence")
    first=o.packets(d.parent/a["owner"]/"native",k,a["client_sha256"])
    second=o.packets(b/"candidate",k,release["client"])
    third=o.packets(c/"native",k,shadow["client"])
    result=compare(first,second,third)
    check(result["native_vs_release"]==release["vs_native"]["measured_exact"]
          and o.compare(first,third)==shadow["vs_base"]
          and o.compare(second,third)==shadow["comparison"]
          and result["same_geometry"]==shadow["same_frames"]
          and (result["same_packet_widths"]==32)==shadow["same_packet_widths"],"replay")
    return dict(profile=k,free=pin,control=other,**result)


if __name__=="__main__":
    d,k,job,control,pin,other=sys.argv[1:]
    print(json.dumps(audit(Path(d),int(k),Path(job),Path(control),pin,other),sort_keys=True))
