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
