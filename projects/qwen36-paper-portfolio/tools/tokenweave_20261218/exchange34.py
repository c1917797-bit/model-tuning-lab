"""TP4 equal exchange plus rank-local BF16 chains on the first two ALT pieces.

Same controls and comparisons as rs34. Each rank receives one quarter from
every peer in rank order, reduces its three zones then gathers the results.
The uneven piece keeps native AR. No new kernel, model execution or timing.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from types import FunctionType

import rs34 as r
from rs34 import check,identity,sha

HERE = Path(__file__).resolve().parent
PARENT = {"rs34.py":"358eccd522dfe6d9c27a12a03c09059012bbff7f3f017569abb8402fed8038e9",
          "rs34_owner.sh":"c0308fcc2fd17feb5f37f09d7192b2d9c62d075809f22e2b7cedc74aa3d5d2f5"}
TREE = "1b7d5c191654b8713620329f449725e0b1207836bd812c60718303573aea82cc"
ORDER = ((0,1,2,3),(0,2,3,1),(0,3,1,2),
         (1,2,3,0),(1,3,0,2),(0,1,2,3),
         (2,3,0,1),(0,2,1,3),(1,2,3,0),
         (0,3,1,2),(1,3,2,0),(2,3,0,1))


def frozen(path):
    check(not path.is_symlink() and path.is_file(), "missing tree receipt")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest()==TREE,"tree digest")
    doc = json.loads(raw)
    cal = doc["calibration"]
    check(doc["passed"] is True and cal["unique_zones"]==len(cal["zones"])==12 and
          (cal["step"],cal["layer"],cal["rows"],cal["source"],cal["mode"])==
          (35,2,7200,"o","identity"),"tree geometry")
    for j,(a,b,c,d) in enumerate(ORDER):
        z = cal["zones"][j]
        check(z["zone"]==j and z["matches"]==1 and z["trees"]==[[[[a,b],c],d]],"tree order")
    return [list(row) for row in ORDER]


def plan(root,rank=None):
    check(Path(r.__file__).resolve()==HERE/"rs34.py" and
          all(sha(HERE/k)==v for k,v in PARENT.items()), "parent reader")
    trees = frozen(Path(os.environ["Q38_EXCHANGE_TREE"]))
    cfg = r.plan(root,rank)
    cfg.update(stage="exchange34",tree_sha256=TREE,order_by_zone=trees,
               parent_pin=cfg.pop("pin"),candidate="equal A2A, 3 BF16 adds per zone, AG on pieces 0,1",
               local_field="rs denotes the post-exchange local sum, no reduce_scatter_tensor")
    cfg["sources"].update({k:sha(HERE/k) for k in ("exchange34.py","exchange34_owner.sh")})
    cfg["pin"]=identity(cfg)
    return cfg


def exchange(t,dist,x,rank):
    """Return rank's contiguous quarter. The caller already bound the tree receipt."""
    check(rank in range(4) and x.ndim==2 and x.shape[1]==r.WIDTH and len(x)>0 and
          len(x)%12==0 and x.dtype==t.bfloat16 and x.is_contiguous(), "A2A input")
    rows = len(x)//12
    received = t.empty_like(x)
    dist.all_to_all_single(received,x)
    # [sender, zone within this receiver's quarter, row, column].
    blocks = received.view(4,3,rows,r.WIDTH)
    out = x.new_empty((3*rows,r.WIDTH))
    for j,(a,b,c,d) in enumerate(ORDER[rank*3:rank*3+3]):
        value = out.narrow(0,j*rows,rows)
        t.add(blocks[a,j],blocks[b,j],out=value)
        value.add_(blocks[c,j])
        value.add_(blocks[d,j])
    return out


def private(fn,**overrides):
    return FunctionType(fn.__code__,dict(fn.__globals__,**overrides),fn.__name__,
                        fn.__defaults__,fn.__closure__)


def run(root,out,pin):
    rank = int(os.environ["RANK"])
    def collect(t,dist,src,index,regular):
        if not regular:
            return r.collect(t,dist,src,index,False)
        x = t.index_select(src,0,index)
        ar = x.clone()
        dist.all_reduce(ar)
        local = exchange(t,dist,x,rank)
        joined = x.new_empty(x.shape)
        dist.all_gather_into_tensor(joined,local)
        return ar,local,joined
    # Keep rs34's fixed inputs, whole AR, native tail, rank and owner checks.
    replay = private(r.edge,collect=collect)
    return private(r.run,plan=plan,edge=replay)(root,out,pin)


def audit(root,out,pin):
    result = private(r.audit,plan=plan)(root,out,pin)
    result["unique_comparisons"]="Replicas counted once. rs_vs_ar checks each local BF16 sum against AR."
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("candidate",type=Path)
    cli.add_argument("results",type=Path,nargs="?")
    cli.add_argument("--out",type=Path)
    cli.add_argument("--pin")
    opt = cli.parse_args()
    if opt.out:
        check(opt.pin and not opt.results,"frozen plan required")
        run(opt.candidate,opt.out,opt.pin)
    else:
        check(bool(opt.results)==bool(opt.pin),"audit plan")
        obj = audit(opt.candidate,opt.results,opt.pin) if opt.results else plan(opt.candidate)
        print(json.dumps(obj,sort_keys=True,allow_nan=False))
        if opt.results and not obj["all_exact"]:
            raise SystemExit(2)
