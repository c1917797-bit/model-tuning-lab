"""Bind the 25-shape VTC module to a fresh five-file Q64 stack.

guard23_deploy.py {build,check,proof} STACK64 GUARD_DIR FRESH_DIR [--owner VERIFY_OWNER]
Run alongside stack64_deploy22.py, outside the new service directory. Use
stack64_budget22.py for verify with the new manifest digest. Keep the original
Q64 measure launcher, SSE audits and separate guard coverage checks.
"""
import argparse
import json
from pathlib import Path
from types import FunctionType

import stack64_deploy22 as base
from gdn21_deploy import MANIFEST, edit, read_source, sha


PARENT = "bc29b8d5f1f6aa7289caff9b97c73b444a6da08bb077d601f4cdee16c6332873"
LAYOUT = "023cc5e7df5aab47741e411c7199aceb5db3203cd8fd91e3d6fe0792358ae4fe"
OLD = "6a26567806c2e38f15f535ffdf678994b64a988ab3fc19041cc6742a7d20dc43"
GUARD = "6d0f6a53b28918d5c0804369dfc947c5c854e3a8e401683d3b3ce33bb5a0188c"
AUDIT = "e1c3cfcefc43e14e3fc8da3179b020558d2c67be6a5e0d9a061aa49d8c70f703"
SITE = {
    "tw_live.py": "5dfcdb20b1c5b12059065e00164cdc54da4adbbf50dca51bdfba38afdcade366",
    "tw_stream.py": "883b933b7f85e8cef6cc87a3ca3eace4938a0da3954631e5571cb72e93aac60a",
    "tw_capture.py": "ea86d3b93fb8a5bbde129e8adb4491367b7effbee9fc31a9ffee27c76634f000",
    "tw_lean.py": "bb5a966e8f73514189bb654124d3f8f33653ac382bca25b27009bd9e0a8b258d",
    "vtc22.py": GUARD,
}
# Independently reconstructed from accepted, single-step, four-rank receipts.
ALLOWED = frozenset((s,p,0,s) for s,p in (
    [(s,7168) for s in range(2,21,2)] + [(s,7296) for s in range(2,19,2)]
    + [(18,128),(18,1792),(20,128),(20,1792),(20,2688),(20,896)]))


def render(parent, guard):
    parent,guard = Path(parent),Path(guard)
    if any(p.is_symlink() or not p.is_dir() for p in (parent,guard)):
        raise ValueError("invalid input directory")
    doc = json.loads(read_source(parent/MANIFEST,PARENT))
    files = {k:read_source(parent/k,v) for k,v in doc["files"].items()}
    if doc["files"]["vtc22.py"]!=OLD or list(SITE)!=base.SITE:
        raise ValueError("unexpected parent ABI")
    payload = read_source(guard/"vtc22.py",GUARD)
    if (payload.count(("_VTC22_FULL48 = frozenset("+repr(sorted(ALLOWED))+")\n").encode())!=1
            or payload.count(LAYOUT.encode())!=1):
        raise ValueError("guard qualification changed")
    files["vtc22.py"] = payload
    for name in ("tw_live.py","vtc22_audit.py"):
        files[name] = edit(files[name],OLD,GUARD)
    # Both original launchers derive pins from the staged files. Keeping
    # their bytes unchanged preserves the sealed verify budget ABI.
    for name,pin in {**base.Q64,**SITE,"vtc22_audit.py":AUDIT}.items():
        if sha(files[name])!=pin:
            raise ValueError("unapproved Q64 source "+name)
        compile(files[name],name,"exec")
    doc.update(scope="Q64 guarded VTC diagnostic",guard23_parent=PARENT,
               guard23_layout=LAYOUT,guard23_shapes=sorted(ALLOWED),
               guard23_generator=sha(read_source(Path(__file__),lf=True)),
               files={name:sha(data) for name,data in files.items()})
    files[MANIFEST]=(json.dumps(doc,sort_keys=True,indent=2)+"\n").encode()
    return files


def deploy(parent,guard,output,create):
    if Path(guard).resolve() in Path(output).resolve().parents:
        raise ValueError("output must be independent of guard")
    # Use the sealed writer's manifest-last creation, import inventory and
    # byte-for-byte reopening. Never edit either input directory.
    writer=FunctionType(base.deploy.__code__,dict(base.deploy.__globals__,
                        render=lambda p:render(p,guard)))
    return writer(parent,output,create)


def proof(owner,output,doc):
    if (doc["guard23_parent"]!=PARENT or doc["guard23_layout"]!=LAYOUT or
            any(doc["files"][k]!=v for k,v in SITE.items())):
        raise ValueError("guard identity")
    return base.proof(owner,output,doc)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("build","check","proof"))
    parser.add_argument("parent",type=Path)
    parser.add_argument("guard",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--owner",type=Path)
    args=parser.parse_args()
    if (args.action=="proof")!=bool(args.owner):
        parser.error("proof requires a verification owner")
    result=deploy(args.parent,args.guard,args.output,args.action=="build")
    if args.owner:
        result=proof(args.owner,args.output,result)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
