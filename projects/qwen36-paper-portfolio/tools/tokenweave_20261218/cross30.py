"""Cross-check identical step+row streams before grouping request-20 digests."""
import json
from hashlib import sha256
from pathlib import Path
import argparse

LEDGER=Path(__file__).resolve().parents[4]/".agents/experiments/exp-20261222-tokenweave-split.yaml"


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def sample(root,owner,arm,pin=None):
    root=Path(root)
    f=root.parent/owner/arm/"q38_observe"/"sample-0.jsonl"
    listing=(root/"tw19wd"/(owner+".evidence")).read_bytes()
    if pin:
        check(sha256(listing).hexdigest()==pin,"bad owner manifest")
    raw=f.read_bytes()
    check(sha256(raw).hexdigest()+"  ./"+arm+"/q38_observe/sample-0.jsonl" in
          listing.decode().splitlines(),"bad sampler binding")
    evidence=sha256()
    scores=[]
    for line in raw.splitlines()[1:]:
        item=json.loads(line)
        core=[item["step"],item["rows"],item["results"]]
        evidence.update(json.dumps(core,separators=(",",":"),sort_keys=True).encode()+b"\n")
        if item["trace26"]:
            for row in item["trace26"]["scores"]:
                scores.append([item["step"],row["hidden"],row["logits"],row["top"]])
    check(len(scores)==512 and scores[505][0]==824,"unexpected probe geometry")
    return evidence.hexdigest(),scores


def compare(ledger):
    data=json.loads(ledger.read_bytes())
    root=Path(data["xy30"]["directory"]).resolve().parent
    base,gold=sample(root,"tw28-match.5OrVm6Kt","Aobs")
    result={"group_id_is_local":True,"entry_stream":base,"records":[]}
    stream,second=sample(root,"tw28-repeat.6SLmOLxG","Aobs")
    check(stream==base and second==gold,"independent reference mismatch")
    classes=[[s[1:3] for s in gold]]
    for row in data["stages"]:
        if row["side"] not in ("A","P","C","Z"):
            continue
        arm="Aobs" if row["side"] in ("A","P") else "Bobs"
        stream,scores=sample(root,row["owner"],arm,row["all_files_sha256"])
        check(stream==base and [x[0] for x in gold]==[x[0] for x in scores],"not the same stream")
        diffs=[[i+1 for i,(l,r) in enumerate(zip(scores,gold)) if l[k]!=r[k]] for k in (1,2,3)]
        vector=[s[1:3] for s in scores]
        if vector not in classes:
            classes.append(vector)
        result["records"].append(dict(name=row["tag"],side=row["side"],changed=diffs,
                                      state_group=classes.index(vector)))
    result["groups"]=len(classes)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--ledger",type=Path,default=LEDGER)
    print(json.dumps(compare(cli.parse_args().ledger),sort_keys=True))
