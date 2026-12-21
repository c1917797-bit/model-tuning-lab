"""Repeat tile28.Z under vLLM-Ascend model_runner_v1's internal layout flag.
Set once in the TP4 workers for both arms. Never change a running service.
"""
import argparse
import json
from pathlib import Path
import tile28 as z
from tile28 import HERE,check,m,instantiate,identity

PINS={"tile28.py":"33536f760aff6c50c6e1b9fc358ace66c23cbd6de20d7026692861647d682aa0",
      "tile28_owner.sh":"e4cc745f554f99fbea32ae900f26dda716ef07ac608679ad01da99fced54c279"}


def plan(root,rank=None):
    check(z.MODE=="Z","explicit Z mode required")
    check(all(m.sha(HERE/f)==h for f,h in PINS.items()),"changed packing")
    cfg,frames=z.plan(root,rank)
    cfg.update(stage="internal28",allow_internal_format=True,tile28_pin=cfg.pop("pin"))
    cfg["sources"].update({f:m.sha(HERE/f) for f in ("internal28.py","internal28_owner.sh")})
    cfg["pin"]=identity(cfg)
    return cfg,frames


def bind(t,dist,d,stream,norm):
    import torch_npu as npu
    t.npu.config.allow_internal_format=True
    result=z.bind(t,dist,d,stream,norm)
    c,n=[result[3][a][0]["wup"] for a in z.ARMS]
    check(npu.get_npu_format(c)==2 and npu.get_npu_format(n)==29,"ND/NZ activation")
    return result


preflight=instantiate(z.preflight,bind=bind)
measure=instantiate(z.measure,bind=bind)


class Session(z.Session):
    def __init__(self,root,rank):
        self.cfg,self.frames=plan(root,rank)
        self.passed=0

    execute=instantiate(m.g.Session.execute,preflight=preflight,measure=measure)


run=instantiate(m.g.run,Session=Session)
audit=instantiate(z.audit,plan=plan)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate",type=Path)
    p.add_argument("results",type=Path,nargs="?")
    p.add_argument("--out",type=Path)
    p.add_argument("--pin")
    args=p.parse_args()
    if args.out:
        check(args.pin and not args.results,"run requires a frozen plan")
        run(args.candidate,args.out,args.pin)
    else:
        check(bool(args.results)==bool(args.pin),"audit requires a frozen plan")
        obj=audit(args.candidate,args.results,args.pin) if args.results else plan(args.candidate)[0]
        print(json.dumps(obj,sort_keys=True,allow_nan=False))
