"""Q64 sensitivity on the eight sampled cycles. Requires the sealed audit hash.

Re-evaluate the measured rank paths independently for every perturbation.
Use --q32 for an independent 68-step baseline. Both step counts (269 and 68)
belong to earlier uninstrumented single runs. Do not
multiply this diagnostic's elapsed values into claimed serving throughput.
"""
import json
from pathlib import Path
from statistics import mean
import sys
import critical33 as c
import cycle35 as z

CYCLES=15
MEASURED_STEPS=269
GAP_SECONDS=49.376
CONTROL="tw27-a64.dBUWCdn5"


def margins(rows,clock,stats,*,steps=MEASURED_STEPS,gap_s=GAP_SECONDS):
    c.check(steps>0 and gap_s>0,"invalid historical budget")
    c.check(len(rows)==4 and all(len(row)==len(stats)>0 for row in rows),"rank clock coverage")
    samples=[]
    for j,s in enumerate(stats):
        times=[r[j] for r in rows]
        metrics=[clock(t) for t in times]
        ix=max(range(4),key=lambda i: metrics[i]["whole"])
        c.check(ix==s["slow_rank"] and metrics[ix]==s["slow_rank_ms"],"critical rank")
        samples.append((times,metrics,metrics[ix]["whole"]))

    def benefit(scale=0,comm=0,consumer=0,which=None):
        def perturb(e,m):
            def delta(op,x,_):
                return scale*x if which is None or op.split(".")[0] in which else 0
            return m["whole"]-c.restore_path(e,delta,comm)-consumer*sum(m[k] for k in ("attention","ba","gdn"))
        return mean(whole-max(perturb(t,m) for t,m in zip(times,metrics))
                    for times,metrics,whole in samples)

    c.check(abs(benefit())<1.e-5,"clock origin")
    target=gap_s*1000/(steps*CYCLES)
    grid={}
    for pct in (10,20,30,40,50,100):
        v=pct/100
        grid[str(pct)]=dict(communication=benefit(comm=v),projection=benefit(v),
                            mlp=benefit(v,which=("mlp",)),attention_gdn_ba=benefit(consumer=v),
                            projection_and_communication=benefit(v,v),joint=benefit(v,v,v))

    def cross(with_cores):
        def scenario(k):
            return benefit(k,k,k if with_cores else 0)
        if scenario(1)<target:
            return None
        low,high=0.,1.
        for _ in range(32):
            mid=(low+high)*.5
            if scenario(mid)<target:
                low=mid
            else:
                high=mid
        return high

    return dict(scenarios_ms=grid,required_ms=target,
                projection_and_communication_fraction=cross(False),joint_fraction=cross(True),
                historical_steps=steps,cycles_per_step=CYCLES)


def budget32(d):
    """Use the same scenarios on the archived Q32 run, preserving its own counts."""
    base=c.run(d)
    f="tw29-cyclec32-audit.json"
    rec=json.loads(c.read(d/"tw19wd"/f,c.PINS[f]))
    info=rec["extra"]["probe"]
    root=d.parent/rec["owner"]/"Bobs"/"q38_overlap29"
    logs=[json.loads(c.read(root/f"rank-{i}.json",sha))["frames"]
          for i,sha in enumerate(info["rank_sha256"])]
    rows=[[line["ms"] for line in log] for log in logs]
    x=margins(rows,c.cycle32.summarize,info["samples"],steps=68,gap_s=16.765)
    s=x["scenarios_ms"]
    c.check(abs(x["required_ms"]-base["goal_ms"])<1.e-6 and
            abs(s["30"]["projection_and_communication"]-
                base["conditional_savings_ms"]["joint_30"])<1.e-5 and
            abs(s["20"]["mlp"]-base["conditional_savings_ms"]["mlp_20"])<1.e-5,
            "Q32 reference mismatch")
    return dict(x,audit=c.PINS[f],owner=rec["owner"],formal=False,accuracy=False,
                scope="Q32 fixed-duration replay. No new service, no throughput claim")


def budget(d,pin):
    wd=d/"tw19wd"
    z.verify()
    report=json.loads(c.read(wd/"tw29-cyclec35-recovered.json",pin))
    c.check(report["sampled"]==list(z.STEPS) and report["control"]==CONTROL and
            report["diagnostic_only"] and not report["formal"] and not report["timing_gain_claim"],
            "not a cycle diagnostic")
    info=report["probe"]
    s=info["samples"]
    c.check(len(s)==len(z.STEPS) and info["partition"]==c.PARTITION,"events")
    owner=d.parent/report["owner"]
    c.check(owner.parent==d.parent and owner.name.startswith("tw29-cyclec35.")
            and (owner/"exit_code").read_text().strip()=="0","owner")
    raw=owner/"Bobs/q38_overlap29"
    receipts=[json.loads(c.read(raw/f"rank-{i}.json",sha)) for i,sha in enumerate(info["rank_sha256"])]
    rows=[]
    for i,r in enumerate(receipts):
        c.check((r["rank"],r["physical"],r["core"],r["vtc"])==(i,i+2,z.CORE,z.VTC)
                and [q["index"] for q in r["frames"]]==list(z.STEPS)
                and [q["n"] for q in r["frames"]]==[q["n"] for q in s],"rank")
        rows.append([q["ms"] for q in r["frames"]])
    _,clock,_=z.readers()
    x=margins(rows,clock,s)
    return dict(x,audit=pin,owner=report["owner"],observed_eligible=report["served"]["eligible_steps"],
                exact_ids=report["comparison"]["full"]["measured_exact"],coverage=report["coverage"],
                samples=[dict(eligible=v["eligible"],n=v["n"],slow=v["slow_physical"],
                              ms={key:v["slow_rank_ms"][key] for key in ("whole","mlp","attention","gdn",
                                  "wait_sum","ar_norm_sum","compute_ar_norm_intersection","vtc_marked_layers")})
                         for v in s],means=report["means"],formal=False,accuracy=False,
                scope="conditional fixed-duration replay. Does not predict inter-rank feedback or new schedules")


if __name__=="__main__":
    d=Path(sys.argv[1]).resolve()
    result=budget32(d) if sys.argv[2]=="--q32" else budget(d,sys.argv[2])
    print(json.dumps(result,sort_keys=True,allow_nan=False))
