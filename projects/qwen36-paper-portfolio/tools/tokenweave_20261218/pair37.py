"""Audit C vs resident selective layout at identical Q64 placements.

Only on two independently rechecked services. Compare span wall on device
including all layers between attention anchors, not end-to-end throughput.
"""
import json
from pathlib import Path
import sys
import span37 as resident
import pair36 as prev
from pair36 import check,span,v


def check_run(doc,mode):
    check(doc["mode"]==doc["binding"]["variant"]==mode and doc["length"]==65536
          and doc["ordered_api_only"] is doc["diagnostic_only"] is True
          and doc["formal"] is doc["formal_performance"] is doc["free_admission"] is False,
          "diagnostic scope")
    r=doc["span"]
    http=doc["alignment"]["http"]
    check(doc["gates"] and all(doc["gates"].values()) and doc["replay_exact"]
          and doc["same_input_ok"] and not r["failures"] and len(set(r["files"]))==4
          and http["warm_exact"]==2 and http["measured_exact"]==32
          and r["anchors"]==list(span.LAYERS) and len(r["samples"])==8,
          "ordered admission")
    bound=doc["binding"]["sample_heights"]
    timed=dict(bound["timed"])
    first={n:i for i,n in bound["control"]}
    check(len(first)==len(bound["control"]) and set(first)==set(timed.values())
          and all(first[n]+1<i for i,n in timed.items()) and
          [[s["index"],s["n"]] for s in r["samples"]]==[list(x) for x in sorted(timed.items())],
          "check chronology")
    plan=dict(control={first[n]:n for n in timed.values()},timed=timed)
    source=v.p.blob(v.HERE/"tw_observe.py")
    render=v.render if mode=="C" else resident.render
    expected=180 if mode=="C" else resident.CHECKS
    check(r["checks"]==len(first)*4*expected and
          r["source"]==doc["binding"]["observer"]==v.sha(render(source,mode,plan)),
          "live numerical coverage")
    if mode=="S":
        receipts=doc["selective_receipts"]
        check(doc["binding"]["packer"]==v.sha(resident.source())
              and doc["layout_roundtrips"]==4*173
              and [(x["rank"],x["physical"],x["weights"]) for x in receipts]==
                  [(i,i+2,173) for i in range(4)]
              and len({x["pid"] for x in receipts})==4
              and len({x["sha256"] for x in receipts})==4,"worker coverage")


def pair(c,s):
    check_run(c,"C")
    check_run(s,"S")
    def common(doc):
        return {k:x for k,x in doc["binding"].items() if k not in
                ("scope","format_policy","variant","observer","packer","same_input_per_frame_per_rank")}
    a,b=c["span"],s["span"]
    check(c["owner"]!=s["owner"] and c["prior"]==s["prior"] and common(c)==common(s)
          and a["layout"]==b["layout"] and a["num_eligible"]==b["num_eligible"],
          "schedule, reference or identity")
    rows=[]
    for x,y in zip(a["samples"],b["samples"]):
        check(all(x[k]==y[k] for k in ("layout","n","step","index")),"frame geometry")
        for r in (x,y):
            check(all(r[k]==val for k,val in span.summarize(r["timings"]).items()),"critical path")
        rows.append(dict(step=x["step"],index=x["index"],n=x["n"],c_ms=x["max_ms"],
                         z_ms=y["max_ms"],physical=[2+x["critical"],2+y["critical"]],
                         saved_ms=x["max_ms"]-y["max_ms"]))
    summary=prev.screen(rows)
    for row in rows:
        row["s_ms"]=row.pop("z_ms")
    return dict(summary,owners=[c["owner"],s["owner"]],rows=rows,
                checks=[a["checks"],b["checks"]],formal=False,throughput_claim=False,
                full_state_credit=False,ordered_only=True,
                note="Observed services. Five proof frames excluded. Same anchor range. "
                     "S changes weights throughout the service and has extra format assertions.")


if __name__=="__main__":
    check(len(sys.argv)==5,"C.json C_SHA S.json S_SHA")
    print(json.dumps(pair(prev.open_run(Path(sys.argv[1]),sys.argv[2]),
                          prev.open_run(Path(sys.argv[3]),sys.argv[4])),sort_keys=True,allow_nan=False))
