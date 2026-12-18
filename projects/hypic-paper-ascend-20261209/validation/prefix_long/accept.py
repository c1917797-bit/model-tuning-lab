"""Strict gate for these eight matched long responses. No tolerance or score averaging."""
from pathlib import Path
import json
import sys
from audit_aligned import summarize
from compare_long import test


def accept(data):
    groups=data.get("cohorts",[])
    ids=sum(groups,[])
    test(len(set(ids))==len(ids)==8 and 30 in ids,"expected matched concurrent native reference")
    for section,prefix in (("paired",""),("waves","wave-")):
        required=ids if section=="waves" or data.get("scope")!="release" else [30]
        test(set(data[section])=={prefix+str(q) for q in required},"incomplete "+section)
    for name,pair in [
        ("cold",data["cold"]),("split_cold",data["split_cold"]),("split_hot",data["split_hot"]),
        *data["paired"].items(),*data["waves"].items()
    ]:
        test(pair["first_schedule_difference"] is None,"different schedule "+name)
        test(pair["first_difference"] is None and pair["same_ids_and_finish"]
             and pair["lengths"][0]==pair["lengths"][1] and pair["finish"][0]==pair["finish"][1],
             "token or termination mismatch "+name)
        test(pair["first_logits_difference"] is None,"different initial logits "+name)
        if name in {"cold","split_cold","split_hot","30","wave-30"}:
            test(pair["states"][32768]["changed"]==0,"post-prefill difference "+name)
    test(data["split_cold"]["states"][16384]["changed"]==0,"cold prefix difference")


if __name__=="__main__":
    result=summarize(*map(Path,sys.argv[1:]))
    print(json.dumps(result,allow_nan=False),flush=True)
    accept(result)
