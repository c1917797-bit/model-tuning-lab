"""Join closed unified QA evidence by profile. A controlled answer never earns a point."""
from pathlib import Path
import json
import subprocess as sp
import sys
from q64_audit import read, digest, check
from review209 import combine, ORDER, WHEEL
from matrix211 import FINAL
from audit225 import CASES, OLD, one

SOURCES = {
    "serial": ("tw219-check.4CcqHFFI/final26", "tw209-serial.TRU5Lrmx",
        "f75ac6cbfc82f1da24e42773e39b41e9dba9500f3a18f5f9a3f507f4b67df421",
        "bce431de62755a8c604c9cf01620af8035e208c8005ca0d787db22302ebc022b"),
    "numeric": ("tw225-link.IsN2qfSj/verify7", "tw225-control.0NchBVPe",
        "c768d0556d7350a399551cd6f9783e3d76d014ddc18860bebf557f94115807e4",
        "7c37cc56b0c52c6a169e583f3b15ed42bb7da546bf5033183210e05ecb38ead8")
}


PINS={"numeric":"ab939bf2c554c147585124731165b1fe2110cff8e7aeb8ede399d64122d640e1",
      "serial":"6af16809d2b8114f974ef081083d99cb5cbf34b8b7926d537877beecf6d55327"}


def sealed(l, key):
    d,job,src,start=SOURCES[key]
    folder,root=l/d,l/job
    check(digest(folder/"inputs.sha256")==src and digest(folder/"started.json")==start
          and not (folder/"failed.json").exists() and not (root/"failure.json").exists(),"review")
    owner=read(folder/"started.json")["source"]
    check(read(root/"identity.json")==owner==read(l/(job.split("-")[0]+"-claim.json"))
          and digest(root/"launch.sha256")==owner["launch"],"controller")
    for path,manifest in ((folder,"inputs.sha256"),(root,"launch.sha256")):
        sp.run(["sha256sum","--quiet","-c",manifest],cwd=path,check=True)
    stop=read(root/"terminal.json")
    expected=(dict(formal=False,reason="serial-collected-review-required") if key=="serial"
              else dict(formal=False,lossless=False))
    pin=digest(folder/"final.json")
    check(stop==expected and read(folder/"closed.json")["sha256"]==pin==PINS[key],"closure")
    return root,read(folder/"final.json"),pin


def verdict(n,exact,correct,lost):
    a,b=correct
    check(type(n) is int and n>0 and all(type(x) is int and 0<=x<=n for x in (a,b,exact)),
          "counts")
    check(len(set(lost))==len(lost) and max(0,a-b)<=len(lost)<=min(a,n-b,n-exact)
          and len(lost)+b-a<=n-exact-len(lost),"paired correctness")
    return dict(count=n,exact=exact,baseline=a,candidate=b,lost=lost,gained=len(lost)+b-a,
                loss_pp=100*(a-b)/n,relative_loss_pct=100*(a-b)/a if a else None,
                score_nonregression=b>=a and not lost,ids_exact=exact==n)


def join(l,v):
    check(digest(v/"review-mmlu.json")==FINAL,"frozen source")
    full=read(v/"review-mmlu.json")["profiles"]
    job,z,pin=sealed(l,"serial")
    rows=[read(job/f"audit{k}-{i}.json") for k,i in ORDER]
    check(z==combine(rows) and z["all_serial_pairs"],"serial")
    gate,c,ctrlpin=sealed(l,"numeric")
    check(c["total"]==len(c["results"])==len(CASES)==7 and c["controlled_only"]
          and not c["accepted"],"controlled scope")
    index={(x["profile"],x["index"]):x for x in c["results"]}
    check(index.keys()==CASES.keys() and len({x["owner"] for x in index.values()})==7,"coverage")
    for key,ordinal in CASES.items():
        k,i=key
        row=index[key]
        check(row["ordinal"]==ordinal,"ordinal")
        if key in OLD:
            check(row["audit"]==OLD[key],"previous")
        else:
            audit=gate/f"audit{k}.json"
            p=full[str(k)]
            receipt=p["receipts"][p["indices"].index(i)]
            check(digest(audit)==row["audit"] and row==dict(one(k,i,read(audit),receipt),audit=row["audit"]),
                  "new checks")
    profiles={}
    for k in ("32","64"):
        p=full[k]
        f=p["frozen"]
        subset=[x for (j,i),x in index.items() if j==int(k)]
        check(p["count"]==14042 and p["version"]=="0.2.0" and
              sorted(x["ordinal"] for x in subset)==sorted(f["lost"]),"MMLU coverage")
        scores={"MMLU":verdict(p["count"],p["exact"],f["correct"],f["lost"])}
        for name,n in (("GSM8K",1319),("HumanEval",164)):
            task=z["groups"][k][name]
            check(task["count"]==task["exact"]==n,"serial gate")
            scores[name]=dict(verdict(n,n,[task["correct"]]*2,[]),tokens=task["tokens"])
        profiles[k]=dict(free=scores,diagnostic_only={name:sum(x[name] for x in subset)
                         for name in ("rows","ids","changed","checks_each","direct")})
    return dict(profiles=profiles,wheel=WHEEL,pins=dict(serial=pin,numeric=ctrlpin,mmlu=FINAL),
                free_pass=all(x["score_nonregression"] and x["ids_exact"]
                              for p in profiles.values() for x in p["free"].values()))


if __name__=="__main__":
    print(json.dumps(join(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
