"""TP4 retained mixed frames, comparing original ALT, join25.C and per-piece Q.

Adapt XY-Serve §5 valid-row transfers and VTC §7.5 destination mapping.
B keeps the exact three native linear calls. It copies each Q piece into
its disjoint final rows immediately, with no BMM or packed Q intermediate.
Both B and C interleave norm2 in original logical order for BA. No BA
operator or service is run. All four frames pass a collective bitwise
gate before any timed burst. Use piece26_owner.sh only via MAIN.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType

import join25 as j
from join25 import (screen, xy, replay, runner, check, sha, identity, HERE,
                    BURST, FIELDS, FRAMES, N, ARMS, instantiate)


def place(dst, q, jobs):
    # Both matrices live on main. Keep the write and the following allocation
    # on that stream. Count/stride include uneven terminal runs, never padding.
    width = q.shape[1]
    for _, src, start, height, hop, stride, count in jobs:
        shape = (count, height, width)
        x = q.as_strided(shape, (hop*width, width, 1), q.storage_offset()+src*width)
        y = dst.as_strided(shape, (stride*width, width, 1), dst.storage_offset()+start*width)
        y.copy_(x)


def grouped(route):
    # Verify both sides against the existing selector independently of strides.
    result = []
    for i, spans in enumerate(route["physical"]):
        jobs = tuple(tuple(a) for a in route["jobs"] if a[0] == i)
        expected = [r for s,h in spans for r in range(s,s+h)]
        rows = [None] * len(expected)
        for _,src,start,height,hop,stride,count in jobs:
            check(min(height,hop,stride,count)>0 and min(src,start)>=0,"bad range")
            for g in range(count):
                lo = src+g*hop
                at = start+g*stride
                check(lo+height<=len(rows) and all(v is None for v in rows[lo:lo+height]),
                      "duplicate or invalid source")
                rows[lo:lo+height] = range(at,at+height)
        check(rows==expected,"logical row drift")
        result.append(jobs)
    check(len(result)==3 and sum(map(len,result))==len(route["jobs"]),"unexpected jobs")
    return tuple(result)


def transformed(ctrl,route,arm):
    if arm == "C":
        return j.transformed(ctrl,route,arm)
    check(arm=="B","unknown candidate")
    raw=Path(ctrl.__file__).read_bytes()
    check(sha256(raw).hexdigest()==xy.LEAN,"source changed")
    source=raw.decode()
    old='            h["q"] = q\n            del q'
    body='''            if i == 0:
                out["q"] = q.new_empty((n,q.shape[1]))
                if d.get("_piece26_verify"):
                    out["q"].fill_(float("nan"))
            if not q.is_contiguous():
                raise RuntimeError("native Q piece not contiguous")
            place(out["q"],q,jobs[i])
            del q'''
    check(source.count(old)==1,"projection anchor")
    source=source.replace(old,body)
    old='            if packed_out and key == "res2":'
    body='''            if key == "q":
                continue
            if key == "norm2":
                pieces = tuple(piece[name] for piece in pending)
                out[key] = scatter(t,pieces,route["logical"])
                release_on_origin()
                del pieces
                for piece in pending:
                    del piece[name]
                continue
'''
    check(source.count(old)==1,"norm2 anchor")
    source=source.replace(old,body+old)
    flow=ModuleType("piece26_B")
    vars(flow).update(place=place,jobs=grouped(route),route=route,scatter=screen.scatter)
    exec(compile(source,"<piece26.B>","exec"),vars(flow))
    check(flow.reference is ctrl.reference and flow.RESTORE=="select","binding")
    return flow,sha256(source.encode()).hexdigest()


programs=instantiate(screen.programs,transformed=transformed)
test_frame=instantiate(j.test_frame,programs=programs)


def plan(root,rank=None):
    prev,frames=j.plan(root,rank)
    check(Path(j.__file__).resolve()==HERE/"join25.py","join binding")
    pins=None
    for n,layout in prev["layouts"].items():
        _,actual,route=programs(layout)
        check(route==prev["runs"][n] and len(set(actual.values()))==3 and
              all(actual[a]==prev["variant_sha256"][a] for a in ("A","C")) and
              actual["B"]!=prev["variant_sha256"]["B"] and (pins is None or actual==pins),
              "candidate drift")
        pins=actual
    cfg=dict(prev,stage="piece26_affine_q_copy",parent_join_sha256=prev["pin"],
             mapping=dict(A="native_cat_select",C="contiguous_runs",B="piecewise_q_contiguous_norm"),
             variant_sha256=pins,all_frames_preflight=True,preflight_nan_fill="B.q",
             ba_row_order="logical",ba_executed=False)
    cfg["sources"].update({f:sha(HERE/f) for f in ("piece26.py","piece26_owner.sh")})
    cfg.pop("pin")
    cfg["pin"]=identity(cfg)
    return cfg,frames


def preflight(t,dist,d,stream,norm):
    layout=xy.layout(xy.deployed(),len(d["x"]))["A"]
    flows,pins,_=programs(layout)
    rec=dict(phase="untimed",layout=layout,variant_sha256=pins,full={},trace={},samples=[])
    for a in ARMS:
        args,accept=replay.preload(t,dist,d,stream,norm,flows[a],layout)
        if a=="B":
            args=(dict(args[0],_piece26_verify=True),*args[1:])
        bad=replay.trace(t,flows[a],args,None,d)
        rec["full"][a]=bad
        if not accept(bad):
            return rec
    rec["complete"]=True
    return rec


class Session:
    def __init__(self,root,rank):
        self.cfg,self.frames=plan(root,rank)
        self.passed=0

    def __getitem__(self,index):
        return self.frames[index]

    def __iter__(self):
        # The runner also iterates to verify the environment before HCCL.
        yield from self.frames
        if self.passed==len(FRAMES):
            yield from self.frames

    def execute(self,t,dist,d,stream,norm):
        if self.passed<len(FRAMES):
            check(len(d["x"])==FRAMES[self.passed][2],"preflight order")
            rec=preflight(t,dist,d,stream,norm)
            if rec.get("complete"):
                self.passed+=1
            return rec
        return test_frame(t,dist,d,stream,norm)


def run(root,out,pin):
    session=None
    def configure(root,rank):
        nonlocal session
        session=Session(root,rank)
        return session.cfg,session
    def step(*args):
        return session.execute(*args)
    instantiate(runner.run,plan=configure,test_frame=step)(root,out,pin)


def audit(root,out,pin):
    cfg,_=plan(root)
    check(cfg["pin"]==pin,"plan changed")
    runner.tw_inputs.private(out)
    check((out.parent/"exit_code").read_text().strip()=="0","owner exit")
    paths=[out/f"rank-{i}.json" for i in range(4)]
    check(set(out.iterdir())==set(paths) and all(p.is_file() and not p.is_symlink() for p in paths),
          "output files")
    reports=[xy.read(p) for p in paths]
    for rank,r in enumerate(reports):
        check((r["rank"],r["physical"])==(rank,rank+2) and r["config"]==cfg and
              len(r["frames"])==2*len(FRAMES),"rank or source mismatch")
        for (step,layer,n),rec in zip(FRAMES,r["frames"]):
            expected=dict(step=step,layer=layer,rows=n,phase="untimed",trace={},samples=[],
                          complete=True,full={a:[] for a in ARMS},layout=cfg["layouts"][str(n)],
                          variant_sha256=cfg["variant_sha256"])
            check(rec==expected,"missing or rejected numerical preflight")
    rows=[]
    for i,g in enumerate(FRAMES):
        row=j.summarize(cfg,g,[r["frames"][i+len(FRAMES)] for r in reports])
        delta=row["pairs"]["B_vs_C"]
        row["incremental"]=delta["promising"] and delta["peak_bytes_saved"]>=0
        row["faster_and_lower_peak"]=row["incremental"] and delta["peak_bytes_saved"]>0
        rows.append(row)
    count=len(rows)*4*len(ARMS)
    full=count*len(replay.ALL_FIELDS)
    measured=count*(len(replay.ALL_FIELDS)+len(FIELDS)*(BURST+N))
    return dict(config=cfg,ranks_sha256=[sha(p) for p in paths],frames=rows,
                preflight_bf16_checks=full,full_bf16_checks=full,
                retained_bf16_checks=count*len(FIELDS)*BURST,timed_tail_bf16_checks=count*len(FIELDS)*N,
                exact_chain_checks=measured,including_preflight_checks=full+measured,
                eligible=dict(C=all(r["clear"]["C"] for r in rows),
                              B=all(r["clear"]["B"] and r["incremental"] for r in rows)),
                faster_and_lower_peak_vs_C=all(r["faster_and_lower_peak"] for r in rows),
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
        run(args.candidate,args.out,args.pin)
    else:
        check(bool(args.results)==bool(args.pin),"audit requires a frozen plan")
        obj=audit(args.candidate,args.results,args.pin) if args.results else plan(args.candidate)[0]
        print(json.dumps(obj,sort_keys=True,allow_nan=False))
