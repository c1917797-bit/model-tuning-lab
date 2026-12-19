"""Generate an ALT deployment on the frozen six-buffer depth-two variant."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import alt_flow
import alt_live

HERE = Path(__file__).resolve().parent
PARENT = "db3f0d65fe1d5dcf3e7baf661d3cbba309aadf1fd214412cfb60ecaa4964dd09"
MANIFEST = "LEAN_VARIANT.json"


def digest(data):
    return sha256(data).hexdigest()


def render(parent):
    parent=Path(parent)
    path=parent/MANIFEST
    if path.is_symlink() or digest(path.read_bytes())!=PARENT:
        raise ValueError("unapproved parent")
    spec=json.loads(path.read_bytes())
    files={}
    for name,pin in spec["files"].items():
        p=parent/name
        if p.is_symlink() or not p.is_file():
            raise ValueError("missing "+name)
        files[name]=p.read_bytes()
        if digest(files[name])!=pin:
            raise ValueError("parent drift "+name)
    spec["alt_base"]=PARENT
    spec["alt_sources"]={name:digest((HERE/name).read_bytes().replace(b"\r\n",b"\n"))
                         for name in ("alt_deploy.py","alt_flow.py","alt_live.py")}
    spec["internal_residual_edges"]=62
    for name,mod in (("tw_lean.py",alt_flow),("tw_live.py",alt_live)):
        new=mod.render(files[name])
        if not isinstance(new,bytes) or new==files[name]:
            raise ValueError("no transform")
        compile(new,name,"exec")
        files[name]=new
        spec["files"][name]=digest(new)
    files[MANIFEST]=(json.dumps(spec,indent=2,sort_keys=True)+"\n").encode()
    return files


def deploy(parent,out,create):
    files=render(parent)
    if create:
        out.mkdir(mode=0o700,parents=False,exist_ok=False)
        for name,data in files.items():
            with (out/name).open("xb") as fp:
                fp.write(data)
    if out.is_symlink() or not out.is_dir():
        raise ValueError("bad output")
    for p in out.iterdir():
        if p.is_symlink() or not p.is_file() or (p.name not in files and p.suffix in
                  (".py",".sh",".pyc",".pyd",".so",".pth",".zip")):
            raise ValueError("unexpected import "+p.name)
    for name,data in files.items():
        if (out/name).read_bytes()!=data:
            raise ValueError("output drift "+name)
    return dict(manifest_sha256=digest(files[MANIFEST]),**json.loads(files[MANIFEST]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("build","check"))
    p.add_argument("parent",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    print(json.dumps(deploy(args.parent,args.output,args.action=="build"),sort_keys=True))
