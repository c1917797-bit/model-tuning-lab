"""Selective load-time packing in an otherwise unchanged Q64 observer.

Preserve ordered HTTP and all original checks. Compare each changed projection
against ND with identical inputs on separate frames. All eight timed frames
use resident weights in all layers. No throughput or free-schedule credit.
"""
from pathlib import Path
from hashlib import sha256
import json
from types import ModuleType
import select37 as policy
import span36 as v
from span36 import check,private,sha,old,base

HERE=Path(__file__).resolve().parent
PINS={"select37.py":"789d5800618ab756c385071e702cd3b35c29a7d213c7bff04325f76c8f8bde19",
      "pack33.py":policy.PARENTS["pack"],
      "span36.py":"6c62c60e19cd3f3b74639feacb0a1a9fcfa071639bd0c72638b748c49128c65c",
      "pack_live28.py":"536c75280deb86c615457e4b8dcc8b7a270b330c97415a6ff7aa177aa7f9618c"}
# Edges 3..62, 60 x (O + GateUp) and 45 x QKVZ. Each has three pieces.
CHECKS=(60*2+45)*3


def source():
    for k,h in PINS.items():
        check(sha((HERE/k).read_bytes().replace(b"\r\n",b"\n"))==h,"pin "+k)
    return policy.render("pack",(HERE/"pack33.py").read_bytes())


def loader():
    body=source()
    mod=ModuleType("pack37")
    exec(compile(body,"<selective37>","exec"),vars(mod))
    return mod


# Same C edge layout and the same device event boundaries. Restore only
# one reference weight per call, on the separate numerical frames.
EDGE=r'''
            keys=("wo","wup","wd","wq")
            selected=("wo","wup","wq") if (i+1)%4!=3 else ("wo","wup")
            fmt={k:int(npu.get_npu_format(d[k])) for k in keys}
            _need29(all(fmt[k]==(29 if k in selected else 2) and d[k].dtype==t.bfloat16
                        for k in keys) and t.npu.current_stream()==self.main
                    and d["wup"].data_ptr()==layers[i].mlp.gate_up_proj.weight.data_ptr()
                    and d["wq"].shape[0]==(4096 if "wq" in selected else 3584)
                    and len(d["x"])==self.n,"resident matrix coverage")
            pieces=[]
            op=lib.nn.functional.linear
            calls={id(d[k]):k for k in keys}
            seen={k:[] for k in keys}
            def linear(x,weight,*a,**k):
                key=calls[id(weight)]
                seen[key].append(len(x))
                y=op(x,weight,*a,**k)
                if self.checking and key in selected:
                    nd=npu.npu_format_cast(weight.detach(),2)
                    _need29(int(npu.get_npu_format(nd))==2 and nd.data_ptr()!=weight.data_ptr(),
                            "independent ND reference")
                    ref=op(x,nd,*a,**k)
                    _need29(y.shape==ref.shape==(len(x),len(weight)) and
                            y.dtype==ref.dtype==t.bfloat16,"projection ABI")
                    self.flags.append(((y.view(t.int16)==ref.view(t.int16)) & t.isfinite(ref)).all())
                    return ref
                return y
            proxy=View(lib,nn=View(lib.nn,functional=View(lib.nn.functional,linear=linear)))
            out=before(proxy,d,*args,**kw)
            k=((self.n+576)//1152)*384
            pieces=seen["wup"]
            _need29(all(r==[k,k,self.n-2*k] for r in seen.values()),"three pieces per projection")
'''


def render(prompt,mode,plan):
    check(mode=="S","expected selective service")
    begin=v.WORKER.index('            w=d["wup"]')
    end=v.WORKER.index('            self.peak=',begin)
    worker=v.WORKER[:begin]+EDGE+v.WORKER[end:]
    core=private(v.render,WORKER=worker)(prompt,"Z",plan)
    check(core.count(b"_mode36='Z'")==1,"observer role")
    core=core.replace(b"_mode36='Z'",b"_mode36='S'")
    b=source()
    live=v.prior.z.LIVE.replace("_check21","_pack_assert28")
    extra="\n\ndef _pack_assert28(ok,why):\n    if not ok:\n        raise RuntimeError(why)\n"
    body=core+extra.encode()+f"\n_PACK28_SHA={sha(b)!r}\n_PACK28_SRC={b!r}\n".encode()+live.encode()
    compile(body,"<tw_observe.selective37>","exec")
    return body


def pack_proofs(owner,observer):
    module=loader()
    root=owner/"Bobs"
    path=root/"q38_pack28"
    files=[path/f"rank-{i}.json" for i in range(4)]
    check(not path.is_symlink() and set(path.iterdir())==set(files),"receipt files")
    proofs=[]
    for rank,p in enumerate(files):
        check(p.is_file() and not p.is_symlink(),"receipt type")
        raw=p.read_bytes()
        v1=json.loads(raw)
        with (root/"q38_observe"/f"sample-{rank}.jsonl").open("rb") as f:
            first=json.loads(f.readline())
        check((v1["rank"],v1["physical"],v1["pid"],v1["source"],v1["packer"])==
              (rank,rank+2,first["pid"],observer,sha(source())),"worker binding")
        module.verify_receipt(v1)
        check(v1["weights"]==173 and len(v1["protected_formats"])==131
              and v1["role_counts"]==dict(g=63,o=63,d=0,q=0,qz=47),"role scope")
        proofs.append(dict(rank=rank,physical=rank+2,sha256=sha(raw),weights=v1["weights"],
                           pid=v1["pid"],memory=v1["memory"],proof_sha256=v1["proof_sha256"]))
    check(len({x["pid"] for x in proofs})==4,"worker uniqueness")
    return proofs


def setup(h,mode):
    ctx,arm,receipts,plan=private(v.setup,render=render)(h,mode)
    ctx.binding.update(packer=sha(source()),scope="15 cycles, O + GateUp + GDN QKVZ",
                       format_policy="static selective before draft load",
                       same_input_per_frame_per_rank=CHECKS)
    return ctx,arm,receipts,plan


def audited_extract():
    import inspect
    source()
    text=inspect.getsource(v.extract)
    check(text.count("180")==2 and CHECKS==495,"parent frame scope")
    env=dict(vars(v))
    exec(compile(text.replace("180",str(CHECKS)),"<extract37>","exec"),env)
    return env["extract"]


expected=private(old.expected,__file__=__file__)
run=private(old.run,_run=private(old._run,_run=private(base.run,expected=expected)))


def audit(ctx,owner,arm,receipts,plan,mode):
    result=private(v.audit,render=render,expected=expected,
                   extract=audited_extract())(ctx,owner,arm,receipts,plan,mode)
    result["selective_receipts"]=pack_proofs(owner,ctx.rendered["tw_observe.py"])
    result["layout_roundtrips"]=4*173
    return result


if __name__=="__main__":
    import inspect
    source()
    env=dict(globals(),argparse=v.argparse)
    text=policy.edit(inspect.getsource(v.main),'choices=("C","Z")','choices=("S",)')
    exec(compile(text,"<main37>","exec"),env)
    env["main"]()
