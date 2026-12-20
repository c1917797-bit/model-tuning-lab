"""XY-Serve selective output placement with ALT logical BA rows preserved.

A: packed cat and inverse select. C: one contiguous-run cat for Q and
norm2. B: grouped views for the same two outputs. Only the logical merge
changes. No BMM, direct-to-stride GEMM, extra communication or online use.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import FunctionType, ModuleType

import grid25
import smooth25 as screen
from smooth25 import xy, replay, runner, check, sha, identity, HERE, BURST, FIELDS, FRAMES, N, ARMS, MIN_MS


def transformed(ctrl,route,arm):
    check(arm in ("B","C"),"unknown merge")
    raw=Path(ctrl.__file__).read_bytes()
    check(sha256(raw).hexdigest()==xy.LEAN,"source changed")
    old='            if packed_out and key == "res2":'
    op=('grid25.merge(t,pieces,n,k)' if arm=="B" else
        'scatter(t,pieces,route["logical"])')
    code=f'''            if key in ("q","norm2"):
                pieces = tuple(piece[name] for piece in pending)
                out[key] = {op}
                if key != "q":
                    release_on_origin()
                del pieces
                for piece in pending:
                    del piece[name]
                continue
'''
    source=raw.decode()
    check(source.count(old)==1,"write anchor")
    source=source.replace(old,code+old)
    flow=ModuleType("join25_"+arm)
    vars(flow).update(route=route,scatter=screen.scatter,grid25=grid25)
    exec(compile(source,"<join25."+arm+">","exec"),vars(flow))
    check(flow.reference is ctrl.reference and flow.RESTORE=="select","binding")
    return flow,sha256(source.encode()).hexdigest()


def instantiate(fn,**bindings):
    return FunctionType(fn.__code__,dict(fn.__globals__,**bindings))


programs=instantiate(screen.programs,transformed=transformed)


def plan(root,rank=None):
    cfg,frames=screen.plan(root,rank)
    check(grid25.__file__ and Path(grid25.__file__).resolve()==HERE/"grid25.py" and
          Path(screen.__file__).resolve()==HERE/"smooth25.py","protocol import")
    layouts=cfg["layouts"]
    shapes={}
    pins=None
    for n,layout in layouts.items():
        _,actual,route=programs(layout)
        check(route==cfg["runs"][n] and len(set(actual.values()))==3 and
              (pins is None or actual==pins),"registration")
        pins=actual
        shapes[n]=grid25.metadata(int(n),layout["k"])
    cfg.update(stage="selective_merge_two_fields",variant_sha256=pins,grid=shapes,
               mapping={"A":"native_cat_select","B":"periodic_views","C":"contiguous_runs"},
               direct_probe_only=False,terminal_probe=False,logical_ba_layout=True,
               fields_merged=["norm2","q"],threshold_both_clocks_ms=MIN_MS)
    cfg["sources"].update({f:sha(HERE/f) for f in ("grid25.py","join25.py","join25_owner.sh")})
    cfg.pop("pin")
    cfg["pin"]=identity(cfg)
    return cfg,frames


def no_terminal(t,dist,d,order,route,accept):
    return None


test_frame=instantiate(screen.test_frame,programs=programs,terminal=no_terminal)


def summarize(cfg,geom,workers):
    # Reuse the exact trace, order, worst rank, fence and tail checks from
    # smooth25.py. There is deliberately no terminal D arm for either merge.
    def no_probe(rows,route):
        check(all(w["terminal"] is None for w in rows),"unexpected terminal")
        return {"all_exact":False}
    result=instantiate(screen.summarize,terminal_stats=no_probe)(cfg,geom,workers)
    for k in ("terminal","selective_read_holdout","selective_write_holdout"):
        del result[k]
    result["clear"]={arm:worth(result["pairs"][arm+"_vs_A"]) for arm in ("B","C")}
    return result


def worth(pair):
    return (pair["promising"] and pair["peak_bytes_saved"]>=0 and
            min(pair[c]["paired_ms_saved"] for c in ("device","wall"))>=MIN_MS)


def audit(root,out,pin):
    cfg,_=plan(root)
    check(cfg["pin"]==pin,"plan changed")
    runner.tw_inputs.private(out)
    check((out.parent/"exit_code").read_text().strip()=="0","owner exit")
    paths=[out/f"rank-{i}.json" for i in range(4)]
    check(set(out.iterdir())==set(paths) and all(p.is_file() and not p.is_symlink() for p in paths),
          "output files")
    reports=[xy.read(p) for p in paths]
    for i,r in enumerate(reports):
        check((r["rank"],r["physical"])==(i,i+2) and r["config"]==cfg
              and len(r["frames"])==len(FRAMES),"rank or source mismatch")
    rows=[summarize(cfg,g,[r["frames"][i] for r in reports]) for i,g in enumerate(FRAMES)]
    count=len(rows)*4*len(ARMS)
    return dict(config=cfg,ranks_sha256=[sha(p) for p in paths],frames=rows,
                full_bf16_checks=count*len(replay.ALL_FIELDS),retained_bf16_checks=count*len(FIELDS)*BURST,
                timed_tail_bf16_checks=count*len(FIELDS)*N,
                exact_chain_checks=count*(len(replay.ALL_FIELDS)+len(FIELDS)*(BURST+N)),
                eligible={a:all(r["clear"][a] for r in rows) for a in ("B","C")},
                holdout_complete=False,model_claim=False,online_policy_changed=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate",type=Path)
    p.add_argument("results",type=Path,nargs="?")
    p.add_argument("--out",type=Path)
    p.add_argument("--pin")
    args=p.parse_args()
    if args.out:
        check(args.pin and not args.results,"run requires a frozen plan")
        FunctionType(runner.run.__code__,dict(vars(runner),plan=plan,test_frame=test_frame))(
            args.candidate,args.out,args.pin)
    else:
        check(bool(args.results)==bool(args.pin),"audit requires a frozen plan")
        obj=audit(args.candidate,args.results,args.pin) if args.results else plan(args.candidate)[0]
        print(json.dumps(obj,sort_keys=True,allow_nan=False))
