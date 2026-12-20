"""Build a Q32 split experiment from the sealed ALT22 + VTC deployment.

  python3 -B split23_deploy.py {build,check,proof} STACK22 NEW_DIR [--owner VERIFY_OWNER]

Use the original mp_run, audit_mix, audit_live and VTC audit commands.
Run split23_coverage.py separately on the resulting worker receipts.
"""
import argparse
import json
from pathlib import Path
from types import FunctionType, ModuleType

import alt22_deploy as alt
from gdn21_deploy import MANIFEST, edit, read_source, sha


HERE=Path(__file__).resolve().parent
PARENT="1224d5a8e12d7d57caa1e02688a137cf4f5190c732a678c7cc7bedb6c7c3a1f9"
OLD="6a26567806c2e38f15f535ffdf678994b64a988ab3fc19041cc6742a7d20dc43"
GENERATOR="1a609e24d8357331c37febfebbc0b3c1fc15e55895831ade6871e1e25e7a374d"
WORKER="b8fa4796fb6294f261ee0b97410dcd6ea6d110fedb55a641640bcb0fcc87806d"
LIVE="023685b4343abbc6d46ce12f9d3e6a5eb2a64375a318ef5d47fd95ab96964774"
AUDIT="3399dcc04e9315434f9c81c074ce42473dbc9760537c533e8d7adb20740a5a4d"


def render(parent):
    parent=Path(parent)
    if parent.is_symlink() or not parent.is_dir():
        raise ValueError("invalid Q32 stack")
    doc=json.loads(read_source(parent/MANIFEST,PARENT))
    files={k:read_source(parent/k,v) for k,v in doc["files"].items()}
    if doc["files"]["vtc22.py"]!=OLD or doc["alt22_actual_input_checks_per_verified_step"]!=189:
        raise ValueError("unexpected parent ABI")
    # Compile only the exact generator, then independently check its output
    # before it is used. No service or installed package is modified.
    path=HERE/"split23.py"
    source=read_source(path,GENERATOR,lf=True)
    job=ModuleType("split23")
    job.__file__=str(path)
    exec(compile(source,str(path),"exec"),vars(job))
    files["vtc22.py"]=job.render()
    for name in ("tw_live.py","vtc22_audit.py"):
        files[name]=edit(files[name],OLD,WORKER)
    for name,pin in (("vtc22.py",WORKER),("tw_live.py",LIVE),("vtc22_audit.py",AUDIT)):
        if sha(files[name])!=pin:
            raise ValueError("unexpected split deployment "+name)
        compile(files[name],name,"exec")
    doc.update(scope="Q32 guarded input split and VTC output, diagnostic only",
               split23_parent=PARENT,split23_source=GENERATOR,
               split23_generator=sha(read_source(Path(__file__),lf=True)),
               files={name:sha(data) for name,data in files.items()})
    files[MANIFEST]=(json.dumps(doc,sort_keys=True,indent=2)+"\n").encode()
    return files


# Retain the audited exclusive-create and manifest-last path. Recompute
# the requested deployment from scratch on check and on every proof.
deploy=FunctionType(alt.deploy.__code__,dict(alt.deploy.__globals__,render=render))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("build","check","proof"))
    parser.add_argument("parent",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--owner",type=Path)
    args=parser.parse_args()
    if (args.action=="proof")!=bool(args.owner):
        parser.error("proof requires a verification owner")
    doc=deploy(args.parent,args.output,args.action=="build")
    if args.owner:
        doc=alt.proof(args.owner,args.output,doc)
    print(json.dumps(doc,sort_keys=True,allow_nan=False))
