"""Narrow Q32 VTC-style GDN output placement on the sealed three-piece parent."""
from pathlib import Path
import argparse
import json

from gdn21_deploy import edit, read_source, sha, MANIFEST, TW

HERE=Path(__file__).resolve().parent
PARENT="5a09b4ec6b2abe04f1addeb5686308a9ad4c10c3f3391a5baafa4fb2a044901d"
SITE=TW+["vtc22.py"]
HOOK='''    import vtc22 as direct
    check(Path(direct.__file__).resolve()==Path(__file__).resolve().with_name("vtc22.py")
          and sha(direct.__file__)=="__PIN__","wrong VTC plugin")
    direct.register("verify" if verify else "measure",Path(os.environ["Q38_WEAVE_DIR"])/"vtc22")
    cache={}'''


def render(parent):
    doc=json.loads(read_source(parent/MANIFEST,PARENT))
    if parent.is_symlink() or doc["tri21_gdn"] is not False or doc["internal_residual_edges"]!=62:
        raise ValueError("plain three-piece parent required")
    files={f:read_source(parent/f,p) for f,p in doc["files"].items()}
    # Intentionally Q32-only. Do not expose a Q64 entry with a stale file contract.
    files.pop("q64_live.py")
    files.pop("q64_audit.py")
    files["vtc22.py"]=read_source(HERE/"vtc22.py",lf=True)
    files["vtc22_audit.py"]=read_source(HERE/"vtc22_audit.py",lf=True)
    files["tw_live.py"]=edit(files["tw_live.py"],"    cache={}",
                             HOOK.replace("__PIN__",sha(files["vtc22.py"])))
    for mode in ("measure","verify"):
        name=mode+".json"
        spec=json.loads(files[name])
        item,=spec["plugins"]
        if item!=dict(key="q38_weave",module="tw_live",files=TW,
                      env={"Q38_WEAVE_DIR":"$TRACE","Q38_WEAVE_MODE":mode}):
            raise ValueError("unexpected parent spec")
        item["files"]=SITE
        files[name]=(json.dumps(spec,separators=(",",":"))+"\n").encode()
    files["audit_live.py"]=edit(files["audit_live.py"],json.dumps(TW),json.dumps(SITE))
    for k,data in files.items():
        if k.endswith(".py"):
            compile(data,k,"exec")
    doc.update(vtc22_base=PARENT,scope="Q32 diagnostics only",
               generator22=sha(read_source(Path(__file__),lf=True)),
               files={f:sha(v) for f,v in files.items()})
    files[MANIFEST]=(json.dumps(doc,sort_keys=True,indent=2)+"\n").encode()
    return files


def deploy(parent,out,create):
    files=render(parent)
    if create:
        out.mkdir(mode=0o700,parents=False,exist_ok=False)
        for k,b in files.items():
            with (out/k).open("xb") as fp:
                fp.write(b)
    if out.is_symlink() or not out.is_dir():
        raise ValueError("deployment path")
    for path in out.iterdir():
        if path.is_symlink() or not path.is_file() or (path.name not in files and
                path.suffix in (".py",".sh",".pyc",".pyd",".so",".pth",".zip")):
            raise ValueError("extra import "+path.name)
    for k,b in files.items():
        if read_source(out/k)!=b:
            raise ValueError("deployment drift "+k)
    return dict(manifest_sha256=sha(files[MANIFEST]),**json.loads(files[MANIFEST]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build","check"))
    p.add_argument("parent",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    print(json.dumps(deploy(a.parent,a.output,a.action=="build"),sort_keys=True))
