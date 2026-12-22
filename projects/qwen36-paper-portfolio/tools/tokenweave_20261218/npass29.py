"""TP4 projection-only screening on four sealed Q32 native frames.

Use the actual C computation with NZ GateUp in both arms. Leave the logical
BA input in both GDN controls. Only the two full-attention edges can vote.
Run as full24.py with Q38_BA_FMT=2 Q38_TILE28=Z. --emit-owner exclusively
creates npass29_owner.sh next to this file; --check-owner verifies it.
No service deployment, Attention, recurrent computation or state mutation.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from types import FunctionType, ModuleType

import full24 as f
import internal28 as gate
from full24 import HERE, n, xy, check, runner, identity, sha
from internal28 import m, z


LEAN = "edaae217daf4f2200a3e02653603c16b3034d642415daeab34ab099aa2df2e2a"
STACK = "b3955acc1a0ad7c981bca1f34d300b3122612b4441e822912c431fee11bb6ccc"
SEALED = {
    "full24.py":"2be3816a3afcf0a6f16f906fd78f51ae947631a9cc29a4bfe4850a3fcb7144f3",
    "full24_owner.sh":"0eac3fa7166635c088132f2e0613d08f47c0ad09e9452c6206223ea85e4c37b9",
    "internal28.py":"89a1e7d8c23508e42b791dc4c00c69d0b051fc01170ef942b40f5dd83cb7bd37",
    "hyper24.py":"6420b435d5204258f20e2adaf358ac5aad6099d17a026ed5472b65040eb37b3d",
    "smooth25.py":"6251398644f310446680f1aef56922726a00bc3d632afcee405b0b9089e5f60a",
    "gatecost26.py":"9ecc93c75543dcb720f690d924eea5d82e9d8a2e44e786ee0466513543cf3bc5",
    "join25.py":"66f9ab7f23d09419e6b848032d93679f2f9e44baea7811176f691306e4d84c14",
    "grid25.py":"5df701cd543307702230f1a75829945cce739114fb3c20b31b7413565e498c36",
    "overlap26.py":"c6a6f3958beebc8cfc0fcf9890c13c169c40a65230d6f0c3ba730de085e0466f",
    **f.PARENT, **gate.PINS, **z.SOURCES, **xy.SOURCES, **n.PROTOCOL,
}
OWNER = "npass29_owner.sh"
THRESHOLD = 0.261
ARMS = ("A","B")
FULL = '''            if key == "norm2" and d.get("route24") == "full":
                # All QKV reads have been submitted. Fence their origin
                # even if no validation read is performed after this burst.
                release_on_origin()
                out[key] = ResidualPieces(tuple(piece[name] for piece in pending),
                                          stream,order,k)
                continue
'''
ANCHOR = '            if spans is not None and key in ("q","norm2"):'


def digest(b):
    return sha256(b).hexdigest()


def edit(body,old,new):
    check(body.count(old)==1,"source anchor "+old)
    return body.replace(old,new)


def owner_body():
    text = (HERE/"full24_owner.sh").read_text(encoding="utf-8")
    check(digest(text.encode())==SEALED["full24_owner.sh"],"owner parent")
    text = edit(text,'"$here/full24.py"', '"$here/npass29.py"')
    text = edit(text,'mkdir -m 700 "$root/results"',
                'export Q38_TILE28=Z Q38_BA_FMT=2\n'
                'test -f "$Q38_VARIANT/../tw26c32/tw_lean.py"\n'
                'mkdir -m 700 "$root/results"')
    return text.encode()


def owner(create=False):
    for name,p in SEALED.items():
        check(sha(HERE/name)==p,"source drift "+name)
    target = HERE/OWNER
    body = owner_body()
    if create:
        with os.fdopen(os.open(target,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o700),"wb") as stream:
            stream.write(body)
    check(target.is_file() and not target.is_symlink() and target.read_bytes()==body,"owner script")
    return dict(owner=str(target),owner_sha256=digest(body),source_sha256=sha(__file__))


def render(raw):
    """For the full-only host dispatcher. Never select by M alone."""
    check(digest(raw)==LEAN,"C projection drift")
    body = edit(raw.decode(),ANCHOR,FULL+ANCHOR)
    compile(body,"<tw_lean.npass29>","exec")
    return body.encode()


def original():
    path = Path(os.environ["Q38_VARIANT"]).resolve(strict=True).parent/"tw26c32"
    manifest = path/"LEAN_VARIANT.json"
    check(path.is_dir() and not path.is_symlink() and not manifest.is_symlink()
          and sha(manifest)==STACK,"C manifest")
    doc = json.loads(manifest.read_bytes())
    check(doc["route26"]=="contiguous" and doc["ba_order"]=="logical"
          and doc["files"]["tw_lean.py"]==LEAN and doc["cross26_base"]==xy.STACK,"C binding")
    source = path/"tw_lean.py"
    check(source.is_file() and not source.is_symlink(),"C source")
    raw = source.read_bytes()
    check(digest(raw)==LEAN,"C loaded bytes")
    return raw


def program(changed):
    raw = original()
    body = render(raw) if changed else raw
    # indices() binds the actual index objects in a weakref cache. Never
    # share that mutable cache between arms, including the two GDN controls.
    mod = ModuleType("npass29_"+("full" if changed else "control"))
    exec(compile(body,"<"+mod.__name__+">","exec"),vars(mod))
    check(mod.reference is f.base.control and mod.RESTORE=="select","reference binding")
    return mod,digest(body)


def describe(rows,control):
    full = rows in f.FULL
    check((rows in f.CONTROL)==(n.geometry(rows) in n.PINS)==(not full),"consumer identity")
    cut = xy.layout(control,rows)["A"]
    return dict(A=cut,B=cut,consumer="full_qkv" if full else "gdn_ba",
                candidate_sha256=digest(render(original())) if full else LEAN,
                fields=list(xy.FIELDS)+([] if full else ["ba"]),
                logical_bytes_avoided_per_rank=4*rows*5120 if full else 0)


def plan(root,rank=None):
    check(n.fmt()==2 and os.getenv("Q38_TILE28")==z.MODE=="Z","explicit ND BA and NZ GateUp")
    check(Path(f.__file__).resolve()==HERE/"full24.py" and Path(z.__file__).resolve()==HERE/"tile28.py"
          and Path(m.__file__).resolve()==HERE/"mix27.py","wrong deployment")
    script = owner()
    parent,frames = f.plan(root,rank)
    ctrl,pin = program(False)
    check(pin==LEAN and tuple(m.FRAMES)==f.FRAMES and
          (xy.BURST,xy.N,xy.PAIRS,xy.WARM)==(6,14,12,2),"protocol")
    entries = {}
    for _,_,rows in f.FRAMES:
        entry = describe(rows,ctrl)
        check(entry["A"]==parent["layouts"][str(rows)]["A"]==entry["B"],"altered cut")
        entries[str(rows)] = entry
    cfg = dict(parent,stage="npass29",full24_pin=parent["pin"],compute_sha256=LEAN,
               projection_parent=STACK,layouts=entries,ordinary_vote=sorted(f.FULL),
               gateup_formats=[2,29],gateup_arms="both_NZ_shared",model_claim=False,
               threshold_both_clocks_ms=THRESHOLD,preflight_fields=list(m.replay.ALL_FIELDS),
               replay_sha256=digest(BODY.encode()),checkpoint_ba="GDN unchanged logical order")
    cfg["sources"].update({**SEALED,OWNER:script["owner_sha256"],"npass29.py":script["source_sha256"]})
    cfg.pop("pin")
    cfg["pin"] = identity(cfg)
    return cfg,frames


def nz(t,d,full):
    import torch_npu as npu
    t.npu.config.allow_internal_format=True
    check(tuple(d["wq"].shape)==(3584 if full else 4096,5120)
          and all(npu.get_npu_format(d[k])==2 for k in ("wup","wo","wd","wq")),
          "projection type or ND source")
    w = z.packed(t,d["wup"],"Z")
    check(npu.get_npu_format(w)==29,"missing GateUp NZ")
    t.npu.synchronize()
    return dict(d,wup=w)


def proof(full,arm,desc,measured):
    calls = xy.BURST*(xy.N+1) if measured else 1
    skip = full and arm=="B"
    return dict(merge_q=calls,merge_norm=0 if skip else calls,
                norm_pieces=calls if skip else 0,ba_calls=0 if full else calls,
                plan=desc["candidate_sha256"] if arm=="B" else LEAN)


def check_route(flow,t,state,order,k,stream,expected):
    idx,inv = order
    a,b,spans = flow._cross_orders[len(idx),k]
    check(a() is idx and b() is inv and len(spans)==36 and
          type(state["res"]) is flow.ResidualPieces and state["res"].stream is stream and
          state["res"].order is order and state["res"].cut==k and
          (state.get("route24")=="full")==expected,"layout route")


def preflight(t,flow,args,d,desc,arm):
    state,ar,norm,order,k,stream = args
    full = desc["consumer"]=="full_qkv"
    skip = full and arm=="B"
    check_route(flow,t,state,order,k,stream,skip)
    merges = []
    old = flow._cross_merge
    def merge(t,parts,spans):
        merges.append(parts[0].shape[-1])
        return old(t,parts,spans)
    def logical(t,f,args,out):
        raw = out["norm2"]
        check((type(raw) is f.ResidualPieces)==skip,"wrong norm2 path")
        if skip:
            out["norm2"] = f.logical_residual(t,raw,stream,order,k)
        return m.replay.logical(t,f,args,out)
    trace = m.instantiate(m.trace,replay=m.replay.Proxy(m.replay,logical=logical))
    flow._cross_merge = merge
    try:
        bad,calls = trace(t,flow,args,d,desc[arm])
    finally:
        flow._cross_merge = old
    check(merges==([] if skip else [d["wup"].shape[1]])+[d["wq"].shape[0]],"mixed merge bypass")
    return dict(failed=bad,calls=calls,merges=merges)


def replay_source():
    text = f.BODY
    text = edit(text,"    control = xy.deployed()",'''    control,_ = program(False)
    d = nz(t,d,n in f.FULL)''')
    text = edit(text,"    candidate,pin = transformed(control,gdn)","    candidate,pin = program(not gdn)")
    text = edit(text,"compute_sha256=xy.LEAN","compute_sha256=LEAN")
    text = edit(text,"    def sample(arm,retain):",'''    result["preflight"] = {}
    counts = result["routes"] = {}
    for arm in ARMS:
        state,order,k = inputs[arm]
        if not gdn and arm=="B":
            state["route24"] = "full"
        rec = preflight(t,flows[arm],(state,ar,norm,order,k,stream),d,desc,arm)
        result["preflight"][arm] = rec
        flag = t.tensor([int(not rec["failed"])],dtype=t.int32,device=device)
        if int(ar(flag).item())!=4:
            return result
        counts[arm] = dict(merge_q=0,merge_norm=0,norm_pieces=0,ba_calls=0,
                           plan=pin if arm=="B" else LEAN)
    def sample(arm,retain):''')
    text = edit(text,"        def call():",'''        skip = not gdn and arm=="B"
        check_route(flow,t,state,order,k,stream,skip)
        hits = counts[arm]
        def call():''')
    text = edit(text,'            if gdn:\n                ba =', '''            hits["merge_q"] += 1
            if type(out["norm2"]) is flow.ResidualPieces:
                hits["norm_pieces"] += 1
            else:
                hits["merge_norm"] += 1
            if gdn:
                hits["ba_calls"] += 1
                ba =''')
    text = edit(text,'    result["complete"] = True','''    for arm in ARMS:
        check(counts[arm]==proof(not gdn,arm,desc,True),"full attention coverage")
    result["complete"] = True''')
    return text


BODY = replay_source()
_scope = dict(f.scope,**globals())
exec(compile(BODY,"<npass29.test_frame>","exec"),_scope)
test_frame = _scope["test_frame"]


def summarize(geom,workers,cuts):
    full = geom[2] in f.FULL
    for worker in workers:
        check(worker["routes"]=={a:proof(full,a,cuts,True) for a in ARMS},"bad hit count")
        for arm in ARMS:
            skips = full and arm=="B"
            expected = ([] if skips else [5120])+[3584 if full else 4096]
            check(worker["preflight"][arm]==dict(failed=[],calls=m.schedule(cuts[arm]),merges=expected),
                  "wrong numerical preflight or merge layout")
    row = m.instantiate(xy.summarize,LEAN=LEAN)(geom,workers,cuts)
    row["unchanged_control"] = not full
    row["candidate_for_holdout"] = full and row["candidate_for_holdout"] and all(
        row[key]["paired_ms_saved"]>=THRESHOLD for key in ("device","wall"))
    return row


def audit(root,out,pin):
    check_scope = m.instantiate(xy.audit,plan=plan,summarize=summarize)
    report = check_scope(root,out,pin)
    extra = len(f.CONTROL)*4*len(ARMS)
    report["ba_reconstruction_checks"] = extra*(xy.BURST+xy.N)
    report["retained_bf16_checks"] += extra*xy.BURST
    report["timed_tail_bf16_checks"] += extra*xy.N
    report["exact_output_checks"] += extra*(xy.BURST+xy.N)
    report["preflight_bf16_checks"] = 4*len(f.FRAMES)*len(ARMS)*len(m.replay.ALL_FIELDS)
    check(report["exact_output_checks"]==2240 and report["preflight_bf16_checks"]==352,
          "field count drift")
    changed = [r for r in report["frames"] if not r["unchanged_control"]]
    check({r["rows"] for r in changed}==f.FULL,"missing full edges")
    report.update(full_candidate_for_holdout=all(r["candidate_for_holdout"] for r in changed),
                  full_norm2_skips_in_bursts=4*len(changed)*(xy.N+1)*xy.BURST,
                  logical_ba_controls=True,formal=False,attention_executed=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate",type=Path,nargs="?")
    parser.add_argument("results",type=Path,nargs="?")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--pin")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--emit-owner",action="store_true")
    mode.add_argument("--check-owner",action="store_true")
    opts = parser.parse_args()
    if opts.emit_owner or opts.check_owner:
        check(not any((opts.candidate,opts.results,opts.out,opts.pin)),"script arguments")
        result = owner(opts.emit_owner)
    elif opts.out:
        check(opts.candidate and opts.pin and not opts.results,"frozen CPU plan required")
        m.instantiate(runner.run,plan=plan,test_frame=test_frame)(opts.candidate,opts.out,opts.pin)
        return
    else:
        check(opts.candidate and bool(opts.results)==bool(opts.pin),"audit pin")
        result = audit(opts.candidate,opts.results,opts.pin) if opts.results else plan(opts.candidate)[0]
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
