"""Read-only replay of XY-Serve single-device receipts. No NPU imports."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
LEDGER=HERE.parents[3]/".agents/experiments/exp-20261222-tokenweave-split.yaml"


def check(ok,why):
    if not ok:
        raise ValueError(why)


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1<<20),b""):
            h.update(buf)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(rec,s):
    data=rec["requests"]
    check(len(data)==len(s["queries"]),"missing request")
    for j,u in enumerate(data):
        check((u["slot"],u["queries"],u["history"])==
              (j,s["queries"][j],s["histories"][j]),"slot geometry")
        table=u["by_row_head"]
        check(len(table)==u["queries"] and all(len(row)==6 and
              all(type(k) is int and 0<=k<=256 for k in row) for row in table),"head range")
        check([sum(z) for z in zip(*table)]==u["by_head"] and
              sum(u["by_head"])==u["differing"],"head sum")
    n=sum(v["differing"] for v in data)
    check(rec.get("differing",rec.get("differing_bf16_elements",{}).get("native"))==n,"total")
    return n


def holdout(owner,suite,rc):
    obj=read(owner/"holdout.json")
    check(obj["suite"]==suite and obj["logical"]==0 and obj["kv_tiles"]==[256,512]
          and obj["source_sha256"]==sha(HERE/"xy_holdout30.py")
          and obj["kernel_sha256"]==sha(HERE/"xy_pairpages30.py")
          and obj["synthetic"] and not any(obj[k] for k in ("timed","formal","model_run")),"binding")
    expected={"short":[("boundaries",731951),("thousand",918607)],
              "decode":[("decode",847639)],"edge64":[("edge64",625807)]}
    check([(x["case"],x["seed"]) for x in obj["cases"]]==expected[suite],"case order")
    passed=True
    for s in obj["cases"]:
        repeat=rows(s["native_repeat"],s)
        between=rows(s["between_groups"],s)
        check(sum(s["queries"])*6*256==s["numel"] and
              [v["kv_tile"] for v in s["groups"]]==[256,512],"shape/order")
        exact=repeat==0
        counts=[]
        for v in s["groups"]:
            n=rows(v,s)
            d=v["differing_bf16_elements"]
            check(set(d)=={"native","repeat","poison","causal"} and
                  (s["native_digest"]==v["candidate_digest"])==(n==0),"digest")
            good=not any(d.values()) and v["changed_last_row_elements"]>0
            check(good==v["exact_screen"],"tile verdict")
            exact=exact and good
            counts.append(n)
        check(s["exact_screen"]==exact and abs(counts[0]-counts[1])<=between<=sum(counts),"case verdict")
        print(s["case"],s["numel"],*counts,"native-repeat",repeat,"between",between)
        passed=passed and exact
    check(obj["exact_screen"]==passed and rc==(0 if passed else 2),"suite verdict")


def new_tiles(owner,tag,card):
    from xy_review30 import audit
    data=read(owner/"sweep.json")
    suite={"next38":"q38","nextl":"llama2","nextq":"qwen2"}[tag]
    binding=data["binding"]
    check(data["suite"]==suite and binding["tile"]==[128,256,256] and
          binding["physical"]==card and binding["logical"]==0 and
          binding["sources"]=={
            "xy_linear30.py":"838bedaecfa04c9ed61ec04a27f574f5e0c1fb45d652776125a6e9bea7f4f912",
            "xy_sweep30.py":"e050c3444a1b8249876b122e410448497c5959c6b49d28d981784f46e77ce484"},
          "frozen NK sweep")
    print(json.dumps(audit(data),sort_keys=True))


def projections(owner,tag):
    name={"direct2":"780af6231a3c3c02abda7b1f55945f3217db45ab4212ee257058a9167ae344ad",
          "direct3":"b98d5689297719f1d2382e3c1b56d6eb5e2d48d7edd7e31fff6b4b56d5ba3433",
          "direct4":"3fa654ac34bcffb3b42ae3ba98a6a5b7511c907b6dcd7b4f12113330b5d960f0",
          "direct6":"838bedaecfa04c9ed61ec04a27f574f5e0c1fb45d652776125a6e9bea7f4f912",
          "direct5":"838bedaecfa04c9ed61ec04a27f574f5e0c1fb45d652776125a6e9bea7f4f912"}[tag]
    data=read(owner/"frames.json")
    selected=[1,8] if tag=="direct6" else [4]
    check(sha(owner/"src"/"xy_linear30.py")==name and
          sha(owner/"src"/"xy_check30.py")==sha(HERE/"xy_check30.py") and
          data["complete"] and data["groups"]==selected and data["scripts"]["kernel"]==name and
          [(r["step"],r["group"]) for r in data["frames"]]==[(i,g) for i in (17,35,48,55) for g in selected],"projection coverage")
    print(tag,"exact",data["exact"],"eligible",data["eligible_groups"])
    for row in data["frames"]:
        timing=row["timing"]
        if timing:
            val=timing["device"]
            print(row["step"],row["group"],val["parent_ms"],val["direct_ms"],val["wins"])
        else:
            check(not row["preflight"]["exact"],"missing time")


def oproj(owner,card):
    from statistics import median
    data=read(owner/"screen.json")
    check([f["m"] for f in data]==[4081,4096,2346,2610],"O projection coverage")
    for v in data:
        c=v["cases"]["4"]
        check(v["seed_w"]==50000+card-2 and v["seed_x"]==v["seed_w"]+v["m"] and
              v["k"]==1536 and v["n"]==5120 and v["order"]==[0,4,4,0]*10,"O shape/order")
        def exact(z):
            return z["bf16_mismatches"]==0 and z["finite"] and z["exact"]
        check(exact(c["preflight"]) and c["exact"] and v["native_stable"] and
              all(len(z)==20 and all(exact(r) for r in z)
                  for z in [v["native_checks"],c["timed_checks"]]),"O bit check")
        a=v["native"]["device_ms"]
        b=c["timing"]["device_ms"]
        check(len(a)==len(b)==20 and min(a+b)>0 and
              abs((median(a)/median(b)-1)*100-c["delta_pct"])<1e-8,"O timing")
        print("O",card,v["m"],median(a),median(b),sum(x>y for x,y in zip(a,b)))


def replay(root,t,item):
    tag=item["slug"]
    card=item["card"]
    name=item["owner"]
    owner=(root/name).resolve(strict=True)
    check(card in (2,3,4,5) and owner.parent==root and
          owner.name.startswith(f"tw30-{tag}.physical-{card}."),"owner path")
    check(read(owner/"physical-mapping.json")==dict(physical=card,logical=0,visible_count=1),"mapping")
    files=t/f"tw30-{tag}.evidence"
    manifest=owner/"SHA256SUMS"
    rc=int((owner/"exit_code").read_text())
    check(sha(files)==item["hash"] and sha(manifest)==item["manifest"] and
          rc==item["audit_return"],"receipt digest")
    for f in (manifest,files):
        subprocess.run(["sha256sum","--quiet","-c",str(f)],check=True,cwd=owner)
    paths={line.split("  ",1)[1] for line in files.read_text().splitlines()}
    check(paths=={"./"+v.relative_to(owner).as_posix() for v in owner.rglob("*")
                  if v.is_file() and not v.is_symlink()},"changed files")
    if tag in ("short","decode","edge64") and rc in (0,2):
        holdout(owner,tag,rc)
    if tag in ("next38","nextl","nextq") and rc==0:
        new_tiles(owner,tag,card)
    if tag in ("direct2","direct3","direct4","direct5","direct6") and rc==0:
        projections(owner,tag)
    if tag in ("oval2","oval3","oval4") and rc==0:
        oproj(owner,card)
    print(tag,card,"recorded exit",rc)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ledger",type=Path,default=LEDGER)
    args=cli.parse_args()
    xy=read(args.ledger)["xy30"]
    t=Path(xy["directory"]).resolve(strict=True)
    items=xy["receipts"]
    check(len({u["slug"] for u in items})==len(items)>0,"empty or duplicate")
    for entry in items:
        replay(t.parent.parent,t,entry)
    print("verified",len(items),"receipts including refusals")
