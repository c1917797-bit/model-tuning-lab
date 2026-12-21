"""Q32 ordered GateUp-only ablation. Aobs is a harness path, not native A.
Change only the layout of 63 GateUp matrices. No TokenWeave hooks, time
claims or global weight policies. Requires held28 and range28 admission.
"""
import argparse
import json
from pathlib import Path
import q32live28 as q
from q32live28 import HERE,base,private,digest,sha,check

PINS={"q32live28.py":"28217e105a681b0cf3b8ab71275df6312ed1e57e5a956b86401d8553dd98cd3e",
      "pack28.py":"44ea8554174a21bd3d8ff737d858793cfb71333a7aabc3639dc68093c3f73b3e"}

LIVE=r'''
_before_pack28=register
def register():
    _before_pack28()
    if not os.getenv("Q38_OBSERVE"):
        return
    from types import ModuleType
    from tw_capture import sha,physical
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    old=NPUModelRunner.load_model
    if getattr(old,"_pack28",False):
        return
    # Use a private module so no helpers shadow the observer's own names.
    m=ModuleType("pack28")
    body=_PACK28_SRC
    _check21(sha256(body).hexdigest()==_PACK28_SHA,"packed source")
    exec(compile(body,"<pack28>","exec"),vars(m))
    def record(data):
        rank=data["rank"]
        _check21(physical(rank)==rank+2,"pack mapping")
        out=Path(os.environ["Q38_OBSERVE"]).parent/"q38_pack28"
        out.mkdir(mode=0o700,parents=False,exist_ok=True)
        _check21(not out.is_symlink() and not out.stat().st_mode&0o077,"pack receipt directory")
        data.update(physical=rank+2,source=sha(__file__),pid=os.getpid(),packer=_PACK28_SHA)
        with (out/f"rank-{rank}.json").open("x",encoding="utf-8") as f:
            print(json.dumps(data,sort_keys=True),file=f)
    load=m.wrap_load_model(old,record)
    load._pack28=True
    NPUModelRunner.load_model=load
'''


def render(prompt):
    for k,h in PINS.items():
        check(digest(HERE/k)==h,"source drift "+k)
    pack=(HERE/"pack28.py").read_bytes()
    check(sha(pack)==PINS["pack28.py"],"packed source bytes")
    data=q.render(prompt)+f"\n_PACK28_SHA={sha(pack)!r}\n_PACK28_SRC={pack!r}\n".encode()+LIVE.encode()
    compile(data,"<tw_observe.pack28>","exec")
    return data


def install(ctx,source,side):
    ctx=private(q.install,render=render)(ctx,source,side)
    ctx.binding.update(variant="gate_up_nz_0_to_62",native_only=False,pack_sources=PINS)
    return ctx


setup=private(q.setup,install=install)
expected=private(q.n.NATIVE.expected,__file__=__file__)
inspect=private(q.n.NATIVE.inspect,expected=expected)
reopen=private(q.reopen,setup=setup,inspect=inspect)


def receipts(root,observer):
    path=root/"q38_pack28"
    paths=[path/f"rank-{rank}.json" for rank in range(4)]
    check(not path.is_symlink() and set(path.iterdir())==set(paths),"workers")
    ranks=[]
    for rank,p in enumerate(paths):
        v=json.loads(q.t.w.blob(p))
        hdr=json.loads(q.t.w.blob(root/"q38_observe"/f"sample-{rank}.jsonl").splitlines()[0])
        check((v["rank"],v["physical"],v["pid"],v["source"],v["packer"])==
              (rank,rank+2,hdr["pid"],observer,PINS["pack28.py"]),"pack identity")
        check(v["shape"]==[8704,5120] and v["layers"]==v["exact_roundtrips"]==63 and
              v["source_format"]==2 and v["destination_format"]==29 and v["last_layer"]==63
              and v["dtype"]=="bfloat16" and v["untouched_registered_tensors"]>0,"layout")
        check(any(v["names"]==[prefix+f"model.layers.{i}.mlp.gate_up_proj.weight" for i in range(63)]
                  for prefix in ("","language_model.")),"scope")
        ranks.append(digest(p))
    return ranks


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    cli.add_argument("order",choices=("A",))
    for name in ("helpers","control","candidate","owner"):
        cli.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True),required=name!="owner")
    opt=cli.parse_args()
    check(bool(opt.owner)==(opt.action=="audit"),"audit owner")
    if opt.owner:
        result,_,_=reopen(opt)
        proof=receipts(opt.owner/"Aobs",result["binding"]["observer"])
        result.update(native_only=False,ablation="NZ layout only",exact_roundtrips=252,pack_receipts=proof,
                      official_performance=False,full_plugin_stack=False)
    else:
        ctx,_,_,_=setup(opt)
        if opt.action=="run":
            private(base.run,expected=expected)(ctx,"Aobs")
            return
        plan,_=expected(ctx,Path("/plan/Aobs"),"Aobs",1)
        result=dict(role="NZ only",binding=ctx.binding,env=plan["plugin_env"],diagnostic_only=True,
                    plugins=plan["plugin_hashes"],launcher=plan["launcher_sha"],native_only=False,
                    simultaneous=True,free_admission=False,formal=False)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if opt.owner and not result["replay_exact"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()
