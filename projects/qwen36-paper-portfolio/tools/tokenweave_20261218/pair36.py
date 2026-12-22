"""Pair only the two controlled Q64 observations, at their original mixed steps.

Re-read both sealed audits using recheck29.sh first. No extrapolation to
production speed or acceptance. A separate service-wide peak is still needed.
"""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median,mean
import sys
import span36 as v
from span36 import check,span

ENTRY="6c62c60e19cd3f3b74639feacb0a1a9fcfa071639bd0c72638b748c49128c65c"
MIN_MS=(16384/42.8187-16384/(37.8175*1.15))*1000/269


def screen(rows):
    check(len(rows)==8 and all(x["c_ms"]>0 and x["z_ms"]>0 for x in rows),"frames")
    saved=[x["c_ms"]-x["z_ms"] for x in rows]
    return dict(mean_saved_ms=mean(saved),median_saved_ms=median(saved),
                sum_reduction=1-sum(x["z_ms"] for x in rows)/sum(x["c_ms"] for x in rows),
                wins=sum(x>0 for x in saved),target_ms=MIN_MS,
                time_screen=median(saved)>=MIN_MS and mean(saved)>=MIN_MS)


def pair(c,z):
    check(c["owner"]!=z["owner"] and c["prior"]==z["prior"],"separate services")
    check(v.sha(Path(v.__file__).read_bytes().replace(b"\r\n",b"\n"))==ENTRY,"reader")
    for run,mode in ((c,"C"),(z,"Z")):
        record=run["span"]
        check(run["mode"]==run["binding"]["variant"]==mode and run["length"]==65536 and
              run["ordered_api_only"] is run["diagnostic_only"] is True and
              run["formal"] is run["formal_performance"] is run["free_admission"] is False,
              "observation mode")
        check(run["gates"] and all(run["gates"].values()) and run["replay_exact"]
              and run["same_input_ok"] and not record["failures"]
              and record["checks"]>0 and record["anchors"]==list(span.LAYERS)
              and len(record["samples"])==8 and len(set(record["files"]))==4,"admission")
        check(run["alignment"]["http"]["measured_exact"]==32 and
              run["alignment"]["http"]["warm_exact"]==2,"full ordered comparison")
        bound=run["binding"]["sample_heights"]
        timed=dict(bound["timed"])
        first={n:i for i,n in bound["control"]}
        check(len(first)==len(bound["control"]) and set(first)==set(timed.values())
              and all(first[n]+1<i for i,n in timed.items()),"check chronology")
        # The observer serializes the first frame per height in timed-height
        # encounter order. Audit metadata sorts by frame number instead.
        plan=dict(control={first[n]:n for n in timed.values()},timed=timed)
        check(record["checks"]==len(plan["control"])*720 and
              set(plan["control"].values())==set(plan["timed"].values())
              and [list(row) for row in sorted(plan["timed"].items())]==
              [[s["index"],s["n"]] for s in record["samples"]],"same-input proof")
        check(v.sha(v.render(v.p.blob(v.HERE/"tw_observe.py"),mode,plan))==
              record["source"]==run["binding"]["observer"],"observer pin")
    def common(run):
        return {k:x for k,x in run["binding"].items() if k not in ("variant","observer")}
    a,b=c["span"],z["span"]
    check(common(c)==common(z) and a["layout"]==b["layout"] and a["source"]!=b["source"]
          and a["num_eligible"]==b["num_eligible"],"reference and batch identity")
    rows=[]
    for x,y in zip(a["samples"],b["samples"]):
        check(all(x[k]==y[k] for k in ("layout","n","step","index")),"same frame")
        for sample in (x,y):
            check(all(sample[key]==val for key,val in span.summarize(sample["timings"]).items()),
                  "critical path drift")
        rows.append(dict(step=x["step"],index=x["index"],n=x["n"],c_ms=x["max_ms"],
                         z_ms=y["max_ms"],physical=[2+x["critical"],2+y["critical"]],
                         saved_ms=x["max_ms"]-y["max_ms"]))
    return dict(screen(rows),owners=[c["owner"],z["owner"]],rows=rows,
                checks=[a["checks"],b["checks"]],max_live_delta=[a["max_live_delta"],b["max_live_delta"]],
                allocator_peak_proven=False,formal=False,throughput_claim=False,
                full_state_credit=False,ordered_only=True)


def open_run(path,pin):
    check(not path.is_symlink() and path.is_file(),"audit file")
    raw=path.read_bytes()
    check(sha256(raw).hexdigest()==pin,"sealed audit")
    return json.loads(raw)


if __name__=="__main__":
    check(len(sys.argv)==5,"C.json C_SHA Z.json Z_SHA")
    print(json.dumps(pair(open_run(Path(sys.argv[1]),sys.argv[2]),
                          open_run(Path(sys.argv[3]),sys.argv[4])),sort_keys=True,allow_nan=False))
