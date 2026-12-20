"""Retrospective geometry hypotheses on the rejected cross run. Not a holdout."""
from pathlib import Path
import json
import sys
from types import FunctionType

import tree_cross22 as cross
from tree_cross22 import ex, model, check


def cuts(n,unit):
    check(type(n) is int and n>=96 and unit in (64,128),"partition domain")
    q=n*(model.WIDTH//4)
    h=((q+3*unit-1)//(3*unit))*unit
    return tuple((j//3)*q+(j%3)*h for j in range(13))


def replay(root,post):
    check(ex.sha(post)=="066d6201bd488940e08a038ff4ed5e1ef4e5eb625bff0d3002a3466184fef978",
          "rejected postprocessor")
    doc=ex.read(post)
    check(doc["passed"] is False and doc["verified_against_original_inputs"] is True
          and doc["totals"]["changed_words"]==444,"original result")
    cfg,frame,trees=cross.plan(root)
    check(cfg["pin"]=="5cebd585a1fa34d95ed7fac779046e894afe470a2df899380877b67d9aaa8308",
          "geometry plan")
    results={}
    for src,edge in cross.EDGES:
        inputs=[model.raw(root,frame,r,src) for r in range(4)]
        for unit in (64,128):
            fun=FunctionType(model.predict.__code__,
                             dict(vars(model),boundaries=lambda n:cuts(n,unit)))
            got=[]
            for key,(n,p) in zip(cross.LABELS,cross.CASES):
                idx=cross.order(n,p)
                got.append(cross.restore(fun([x[idx] for x in inputs],trees,"identity"),p))
            record=cross.evidence(got)
            actual=doc["observed"][edge]
            results.setdefault(str(unit),{})[edge]=dict(
                matrices={k:v==actual["matrix_sha256"][k]
                          for k,v in record["matrix_sha256"].items()},
                contrasts_exact=record==actual)
            del got
        del inputs
    return dict(retrospective=True,original_rejection_retained=True,
                holdout=False,performance=False,request_replay=False,results=results)


if __name__=="__main__":
    print(json.dumps(replay(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
