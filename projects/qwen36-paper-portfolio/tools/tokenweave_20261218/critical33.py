"""Read the four actual mixed cycles and estimate which intervention can matter."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys
import cycle32
from tri21_flow import width

PINS={"cycle32.py":"7171ce66de2e37a1303f50676ef51564be490fd6f176144ecbf54510452095ef",
      "tw29-cyclec32-audit.json":"1fc80144094b6427457038098b80996a211f7f0f40356e8164264d9cfb81cd20"}
TARGET=16.765*1000/(68*15)
PARTITION=["o","mlp","q","merge_norm","merge_q","wait_sum","projection_other",
           "attention","ba","gdn","consumer_other"]


def check(ok,why):
    if not ok:
        raise ValueError(why)


def read(path,pin):
    check(not path.is_symlink() and path.is_file(),"source")
    b=path.read_bytes()
    check(sha256(b).hexdigest()==pin,"digest")
    return b


def spans(e,layer):
    def span(k):
        x,y=(e[str(layer)+"/"+k+"."+p] for p in ("start","end"))
        check(0<=x<=y<=e["done"]+.002,"cycle bounds")
        return x,y
    comm=[span(f"{k}.{j}") for k in ("ar1","ar2") for j in range(3)]
    def describe(k):
        x,y=span(k)
        both=sum(max(0,min(y,w)-max(x,v)) for v,w in comm)
        check(both<=y-x+.002,"nested communication")
        return [y-x,both]
    return {f"{k}{j}":describe(f"{k}.{j}") for k in ("o","mlp","q") for j in range(3)}


def restore_path(e,scale,comm_frac=0.):
    """Fixed-duration two-stream replay. Other-rank feedback is unobserved.

    Retain the residual after each max(predecessors) and every dependency.
    Use only elapsed intervals measured within the same rank.
    """
    check(0<=comm_frac<=1,'reduction fraction')
    saved = 0.
    for i in range(2,6):
        pref = f"{i}/"
        def when(key):
            return e[pref+key]
        def duration(op):
            return when(op+".end")-when(op+".start")
        shift=last_comm=0.
        comm_end=[]
        advances=[]
        for j in range(9):
            if j>=3:
                wait=f"wait.{j-3}"
                left=when(wait+".start")
                original=comm_end[j-3]
                # Apply the same measured delay after both dependencies.
                shift=max(left,original)-max(left-shift,original-advances[j-3])
            name=("o","mlp","q")[j//3]+"."+str(j%3)
            elapsed=duration(name)
            shortened=scale(name,elapsed,duration("mlp.1"))
            check(0<=shortened<=elapsed,"negative or unbounded counterfactual")
            shift += shortened
            if j<6:
                producer=when(name+".end")
                prev=comm_end[-1] if comm_end else when("begin")
                diff=max(producer,prev)-max(producer-shift,prev-last_comm)
                end=when(f"ar{1+j//3}.{j%3}.end")
                diff+=comm_frac*duration(f"ar{1+j//3}.{j%3}")
                comm_end.append(end)
                advances.append(diff)
                last_comm=diff
        saved+=shift
    return saved


def sensitivity(e):
    def gain(tag):
        def shorten(name,ms,second):
            if tag=="first_like_second":
                return max(0.,ms-second) if name=="mlp.0" else 0.
            kind,percent=tag.split("_")
            return ms*(int(percent)/100) if kind=="all" or name.startswith(kind+".") else 0.
        return restore_path(e,shorten)
    values={tag:gain(tag) for tag in ("all_0","first_like_second","mlp_20","all_20","all_40","all_50","all_100")}
    for fraction in (0.2,0.3):
        values["joint_"+str(round(100*fraction))]=restore_path(e,
                lambda name,ms,second: ms*fraction, fraction)
    check(abs(values["all_0"])<.00001,"timing baseline")
    check(0 <= values["mlp_20"] <= values["all_20"]+.00001 and
          values["all_20"] <= values["all_40"]+.00001 and
          values["all_40"] <= values["all_50"]+.00001 and
          values["all_50"] <= values["all_100"]+.00001,"monotone path")
    return values


def assess(e,n):
    baseline=cycle32.summarize(e)
    check(abs(sum(baseline[k] for k in PARTITION)-baseline["whole"])<.005,"cycle partition")
    check(width(n)==2304,"different shape distribution")
    grouped=[spans(e,i) for i in range(2,6)]
    pieces={k:[sum(part[k][j] for part in grouped) for j in range(2)] for k in grouped[0]}
    total=sum(x for x,_ in pieces.values())
    overlap=sum(x for _,x in pieces.values())
    check(abs(overlap-baseline["compute_ar_norm_intersection"])<.005 and
          abs(total-sum(baseline[k] for k in ("o","mlp","q")))<.005,"repeated time")
    # O 1536->5120, gate+up 5120->8704, down 4352->5120 on all four
    # transitions. QKV for one attention and QKVZ for the remaining three.
    tf=2*n*5120*(4*(1536+8704+4352)+3584+3*4096)/1e12
    return dict(pieces=pieces,local_sensitivity=sensitivity(e),ms={k:baseline[k] for k in PARTITION},
                whole=baseline["whole"],projection_ms=total,ops_tf=tf,
                projection_rate=tf*1000/total,
                projection_only_required_rate=tf*1000/(total-TARGET),
                projection_only_required_factor=total/(total-TARGET),
                attention_cycle=baseline["attention_cycle"],overlap=overlap,
                ar_norm=baseline["ar_norm_sum"],gate0=sum(baseline[f"{i}/gate"] for i in range(2,6)))


def run(d):
    here=d/"tw19wd"
    read(Path(cycle32.__file__),PINS["cycle32.py"])
    report=json.loads(read(here/"tw29-cyclec32-audit.json",PINS["tw29-cyclec32-audit.json"]))
    p=report["extra"]["probe"]
    check(p["partition"]==PARTITION and len(p["rank_sha256"])==len(p["samples"])==4,
          "samples")
    raw=d.parent/report["owner"]/"Bobs"/"q38_overlap29"
    receipts=[json.loads(read(raw/f"rank-{i}.json",sha)) for i,sha in enumerate(p["rank_sha256"])]
    check([f["rank"] for f in receipts]==list(range(4)) and
          [f["physical"] for f in receipts]==[2,3,4,5],"rank mapping")
    rows=[]
    for j,s in enumerate(p["samples"]):
        group=[]
        for q in receipts:
            line=q["frames"][j]
            check(line["n"]==s["n"] and line["index"]==s["eligible"],"sample metadata")
            group.append(assess(line["ms"],s["n"]))
        k=max(range(4),key=lambda rank:group[rank]["whole"])
        check(k==s["slow_rank"] and group[k]["whole"]==s["slow_rank_ms"]["whole"],"critical rank")
        impact={tag:group[k]["whole"]-max(row["whole"]-row["local_sensitivity"][tag] for row in group)
                for tag in group[k]["local_sensitivity"]}
        rows.append(dict(estimated_ms_saved=impact,eligible=s["eligible"],n=s["n"],slow_physical=k+2,**group[k]))
    avg={k:mean(r["ms"][k] for r in rows) for k in PARTITION}
    pieces={k:[mean(r["pieces"][k][j] for r in rows) for j in range(2)] for k in rows[0]["pieces"]}
    estimates={k:mean(r["estimated_ms_saved"][k] for r in rows) for k in rows[0]["estimated_ms_saved"]}
    return dict(conditional_savings_ms=estimates,owner=report["owner"],pins=PINS,rows=rows,means=avg,pieces=pieces,goal_ms=TARGET,
                ordered=report["ordered_exact"],formal=False,causal=False,gain_claim=False)


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]).resolve(strict=True)),sort_keys=True,allow_nan=False))
