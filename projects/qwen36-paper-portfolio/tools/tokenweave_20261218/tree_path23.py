"""TBIK-inspired field test of the previously frozen four-rank addition trees.

Run on the source machine. No extra inference or raw row values required.
Re-open both observed arms, compare exact pre/post hashes, and separately
report when different HCCL zones implement the very same addition tree.
A match does not assert a deployment can predict a new native schedule.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import probe23 as probe
from probe23 import check, digest, read

TRAIN="1b7d5c191654b8713620329f449725e0b1207836bd812c60718303573aea82cc"
HOLD="07f4f4f2f9ca2acdd73cde0e73e712456c3560bf0701e45540897688d797e308"
PROBE="0e56fd106358106348c2d27ba6daaf2d671ed38dc06d5a339001484b7a32edfd"


def load_trees(folder):
    source=folder/"tw22-tree-audit.json"
    holdout=folder/"tw22-hold-audit.json"
    check(digest(source)==TRAIN and digest(holdout)==HOLD,"tree evidence changed")
    old,held=read(source),read(holdout)
    check(old["passed"] and held["unique_exact_formula"]=="tp4_k64" and
          held["passed"] and held["matrix_count"]==8,"invalid calibration")
    rows=old["calibration"]["zones"]
    check(len(rows)==12 and all(row["zone"]==i and len(row["trees"])==1
          for i,row in enumerate(rows)),"missing signature")
    # Equality classes, not merely equal intervals. No fitting on the probes.
    tags=[json.dumps(d["trees"][0]) for d in rows]
    return [tags.index(x) for x in tags]


def signature(loc,classes):
    parts=probe.signature(loc)
    check(parts and parts[0][1]==0 and parts[-1][2]==5120 and
          all(x[2]==y[1] for x,y in zip(parts,parts[1:])),"incomplete signature")
    result=[]
    for z,lo,hi in parts:
        name=classes[z]
        if result and result[-1][0]==name:
            result[-1]=(name,hi)
        else:
            result.append((name,hi))
    return result


def compare_rows(left,right,keys,classes,disagreements,first):
    table={k:Counter() for k in ("all","first","last","split","unsplit","both_full",
                                   "different_output","identical_output","first_token_flip")}
    by_request=[]
    check(len(set(keys))==len(keys)==32,"expected 32 requests")
    for key in keys:
        per=Counter()
        for pos in probe.fx.ANCHORS23:
            uid=key,pos
            check(uid in left and uid in right,"anchor missing, check prefix cache")
            a,b=left[uid],right[uid]
            ctr=probe.contrast(a,b)
            u,v=ctr["placement"]
            check(not u["split"],"non-native control")
            aa,bb=signature(u,classes),signature(v,classes)
            same=aa==bb
            same_zone=ctr["conditional_k64"][0]==ctr["conditional_k64"][1]
            marks=["rows","first_difference_"+ctr["first_observed"]]
            if v["split"]:
                pre=dict(v,local=v["row"],length=v["total"])
                marks.append("split_preserves_signature" if signature(pre,classes)==bb
                             else "split_changes_signature")
            if ctr["same_input"] and ctr["same_local"]:
                marks.append("matched_gemm")
                marks.append(("same_tree" if same else "other_tree")+
                             ("_same_output" if ctr["same_reduced"] else "_other_output"))
                if not same_zone and same:
                    marks.append("different_zone_same_tree")
            groups=["all","split" if v["split"] else "unsplit",
                    "different_output" if key in disagreements else "identical_output"]
            if key in first:
                groups.append("first_token_flip")
            if pos==0:
                groups.append("first")
            if pos==65535:
                groups.append("last")
            if u["length"]>=7168 and v["total"]>=7168:
                groups.append("both_full")
            for g in groups:
                table[g].update(marks)
            per.update(marks)
        by_request.append(per)
    check(table["all"]["rows"]==384,"audit coverage")
    return dict(counts=table,
                requests_with_all_reduce_difference=sum(p["first_difference_all_reduce"]>0 for p in by_request),
                requests_with_changed_input=sum(p["first_difference_input"]>0 for p in by_request),
                requests_with_changed_local_projection=sum(p["first_difference_local_projection"]>0 for p in by_request))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("helpers","frozen","control","candidate","report"):
        parser.add_argument("--"+k,required=True,type=Path)
    opt=parser.parse_args()
    check(digest(Path(probe.__file__))==PROBE,"probe changed")
    classes=load_trees(opt.helpers.parent/"tw22route")
    ctx=probe.setup(opt.helpers.resolve(strict=True),opt.frozen.resolve(strict=True))
    a=probe.inspect(ctx,opt.control.resolve(strict=True),"Aobs")
    b=probe.inspect(ctx,opt.candidate.resolve(strict=True),"Bobs")
    results=probe.compare(a,b)
    receipt=read(opt.report)
    check(receipt["free_admission"] and receipt["formal_performance"] is False
          and all(receipt[k]==json.loads(json.dumps(v,allow_nan=False)) for k,v in results.items()),
          "comparison changed")
    out=compare_rows(a[2],b[2],probe.free.obs.fc.KEYS[2:],classes,
                     set(results["full"]["differences"]),set(results["initial"]["first_mismatch_keys"]))
    out.update(held=HOLD,training=TRAIN,tree_labels=classes,source=digest(opt.report),
               formal=False,causal_attribution=False,performance=False,
               source_file=digest(Path(__file__)))
    print(json.dumps(out,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
