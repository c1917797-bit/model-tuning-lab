"""Independent Q32 deployment for the contiguous XY-Serve-inspired write-back."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import FunctionType, ModuleType

HERE=Path(__file__).resolve().parent
BASE="0dd19f3133e33ecfac60801399fa74819655c3dc51bd231a99c41bf6fa6e52e2"
TRANSFORM="99a524a6c7cf01f137bb2ba617be533c22659b000c6024139a22df4fceb185c1"
LEAN="edaae217daf4f2200a3e02653603c16b3034d642415daeab34ab099aa2df2e2a"


def load(name,pin):
    path=HERE/name
    data=path.read_bytes().replace(b"\r\n",b"\n")
    if path.is_symlink() or sha256(data).hexdigest()!=pin:
        raise ValueError("unapproved generator "+name)
    mod=ModuleType(path.stem)
    mod.__file__=str(path)
    exec(compile(data,str(path),"exec"),vars(mod))
    return mod


base=load("norm24_plugin.py",BASE)
cross=load("cross26.py",TRANSFORM)
read,need,digest=base.read,base.need,base.digest


def render(parent,route):
    parent=Path(parent)
    need(route=="logical" and parent.is_dir() and not parent.is_symlink(),"parent or route")
    doc=json.loads(read(parent/base.MANIFEST,base.PARENT))
    files={name:read(parent/name,pin) for name,pin in doc["files"].items()}
    live=files["tw_live.py"]
    for marker in (b"cache[n]=flow.indices(",b"k=((n+576)//1152)*384",b"import tw_lean as flow"):
        need(live.count(marker)==1,"selector contract")
    files["tw_lean.py"]=cross.projection(files["tw_lean.py"])
    need(digest(files["tw_lean.py"])==LEAN,"unknown restored projection")
    doc.update(cross26_base=base.PARENT,route26="contiguous",ba_order="logical",
               cross26_transform=TRANSFORM,build_helper=BASE,
               cross26_builder=digest(read(Path(__file__)).replace(b"\r\n",b"\n")),
               files={name:digest(data) for name,data in files.items()})
    files[base.MANIFEST]=(json.dumps(doc,sort_keys=True,indent=2)+"\n").encode()
    return files


def deploy(parent,target,route="logical",create=False):
    # Reuse the exclusive creator and full readback. Never modify the parent module.
    return FunctionType(base.deploy.__code__,dict(vars(base),render=render))(parent,target,route,create)


def coverage(doc,owner,projection_json,vtc_json):
    mod=load("vtc22_coverage.py",base.COVERAGE)
    mod.SITE={k:doc["files"][k] for k in mod.SITE}
    mod.REASONS|={"capture","no_builder","stale","layout"}
    proof=mod.inspect(owner,projection_json,vtc_json)
    p=json.loads(read(Path(projection_json)))
    need(doc["files"]["tw_lean.py"]==LEAN and p["mode"] in ("verify","measure"),"unbound site")
    verify=p["mode"]=="verify"
    steps=p["eligible_steps"] if verify else 1
    need(steps>=1,"no service hits")
    for rank in range(4):
        trace=Path(owner)/"candidate"/"q38_weave"/f"rank-{rank}.jsonl"
        head,*rows=[json.loads(line) for line in read(trace).splitlines()]
        need(head["core"]==LEAN and len(rows)==steps,"core or trace count")
        for i,r in enumerate(rows,1):
            n=r["n"]
            need(r["step"]==i and 7168<=n<=8064 and n%2==0 and
                 r["k"]==((n+576)//1152)*384 and r["calls"]==63,"selector or layer count")
            if verify:
                need(r["checks"]==r["input_checks"]==189 and
                     r["failed"]==r["input_failed"]==[],"input or boundary mismatch")
            else:
                need(not {"checks","input_checks","failed","input_failed"} & r.keys(),"timing mode")
    return dict(proof,route26=doc["route26"],ba_order=doc["ba_order"],
                actual_input_checks=steps*189*4 if verify else 0,
                selector_eligible_steps_per_rank=steps,merge_instrumented=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("build","check","coverage"))
    cli.add_argument("parent",type=Path)
    cli.add_argument("target",type=Path)
    cli.add_argument("--reports",nargs=3,type=Path)
    a=cli.parse_args()
    if (a.action=="coverage")!=bool(a.reports):
        cli.error("coverage requires --reports OWNER LIVE VTC")
    doc=deploy(a.parent,a.target,create=a.action=="build")
    if a.reports:
        doc=coverage(doc,*a.reports)
    print(json.dumps(doc,sort_keys=True,allow_nan=False))
