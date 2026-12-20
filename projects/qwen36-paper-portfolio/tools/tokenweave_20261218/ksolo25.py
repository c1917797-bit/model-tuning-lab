"""Physical-5 fallback. Serial synthetic templates, not a TP4 control."""
import argparse
import json
from pathlib import Path
import os

import kprobe25 as kp
import match25 as match
from transfer25r import KPIN,check,digest,HERE

REAL="0f185bd4d4979aa69cdcbb9d45d85110ced919ee10162e032fe68b04d36eccdc"


def setup():
    cfg=kp.load_plan(HERE/"kprobe25-plan.json",KPIN)
    return cfg,kp.identity([KPIN,5,digest(__file__),digest(match.__file__),
                             digest(HERE/"transfer25r.py")])


def run(pin):
    cfg,sha=setup()
    check(pin==sha,"plan")
    import torch as t
    import torch_npu as npu
    import tw_capture
    t.set_num_threads(1)
    t.npu.set_device(0)
    check(t.npu.device_count()==1 and tw_capture.physical(0)==5,"physical")
    dev=t.device("npu:0")
    root=Path(os.environ["QWEN_RUN_EVIDENCE"])
    with t.inference_mode(),(root/"synthetic.jsonl").open("x",buffering=1) as log:
        for index,bank in enumerate(cfg["banks"]):
            weights=[kp.nd(t,npu,kp.weight(t,b).to(dev),kp.N,dev) for b in bank]
            for m in kp.HEIGHTS:
                item=kp.segment(t,npu,dev,m,weights)
                print(json.dumps(dict(item=item,physical=5,index=index,pin=sha)),file=log)


def audit(owner,pin,root,stream):
    cfg,sha=setup()
    check(sha==pin and (owner/"exit_code").read_text().strip()=="0" and
          json.loads((owner/"physical-mapping.json").read_bytes())==
          dict(physical=5,logical=0,visible_count=1),"owner")
    path=owner/"synthetic.jsonl"
    it=iter(map(json.loads,path.read_bytes().splitlines()))
    runs=[]
    for i in range(len(cfg["banks"])):
        vals={}
        for m in kp.HEIGHTS:
            rec=next(it)
            check(rec["index"]==i and rec["pin"]==pin and rec["physical"]==5 and
                  rec["item"]["height"]==m,"execution")
            vals[m]=kp.expand(rec["item"])
        runs.append(vals)
    check(next(it,None) is None,"trailing data")
    labels,result=kp.synthetic(runs)
    # Common channels span template banks on a single chip, not four devices.
    result["common_templates_same"]=result.pop("cross_rank_control")
    result["by_template"]=result.pop("by_rank")
    actual=HERE/"tw25-row-audit.json"
    check(digest(actual)==REAL,"retained scalar")
    reference=kp.evaluate(labels,json.loads(actual.read_bytes())["scalar"])
    source=match.helpers(root,stream)
    stats=[match.placement(source,m,labels[m]) for m in kp.HEIGHTS if m%2==0]
    return dict(owner=owner.name,pin=pin,source_sha=digest(path),measured_tp4=False,
                formal=False,physical=5,synthetic=result,comparison=reference,
                placement=stats,rows=sum(z["n"] for z in stats),
                current=sum(z["current_mismatch"] for z in stats),
                minimum=sum(z["minimum_mismatch"] for z in stats),
                hardware_order_identified=False,numerical_gate_passed=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    cli.add_argument("--pin")
    for x in ("owner","helpers","stream"):
        cli.add_argument("--"+x,type=Path)
    opt=cli.parse_args()
    if opt.action=="run":
        run(opt.pin)
    elif opt.action=="plan":
        print(setup()[1])
    else:
        print(json.dumps(audit(opt.owner,opt.pin,opt.helpers,opt.stream),
                         sort_keys=True,allow_nan=False))
