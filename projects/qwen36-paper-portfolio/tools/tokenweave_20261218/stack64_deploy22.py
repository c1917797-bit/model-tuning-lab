"""Extend the pinned Q32 stack with Q64 transport, without changing its plugin.

python3 -B stack64_deploy22.py {build,check} "$D/tw21tl" "$D/tw22stack64"
python3 -B stack64_deploy22.py proof "$D/tw21tl" "$D/tw22stack64" --owner "$owner"
Proof is supplemental to the Q64 owner, SSE, scheduling and coverage audits.
Keep the independent Q64 verification budget wrapper outside this directory.
"""
import argparse
import json
from pathlib import Path
from types import FunctionType

import stack22 as stack
from gdn21_deploy import MANIFEST, TW, edit, read_source, sha


Q32 = "1224d5a8e12d7d57caa1e02688a137cf4f5190c732a678c7cc7bedb6c7c3a1f9"
ALT = "8b868c02348c3b11c73c0f23a90ad252e7f132e0cb7b7fb6e851201d28fed24c"
Q64 = {
    "q64_live.py": "c3eee4577cc272ca7d73d13637fb1a01c12f89930b204293e3ea6611b3d3a9d8",
    "q64_audit.py": "6dc3816af77b09a9f1fd21a724e68e11c7f5b65450fa159c93bb6a7cf15bd303",
}
SITE = TW + ["vtc22.py"]


def checked(files,pin):
    if sha(files[MANIFEST])!=pin:
        raise ValueError("unapproved manifest")
    doc = json.loads(files[MANIFEST])
    if {k:sha(v) for k,v in files.items() if k!=MANIFEST}!=doc["files"]:
        raise ValueError("manifest payload drift")
    return doc


def compose(short,long):
    doc = checked(short,Q32)
    checked(long,ALT)
    if doc["alt22_residual"]!=ALT or set(Q64).intersection(short):
        raise ValueError("unexpected stack parent")
    for mode in ("measure","verify"):
        spec = json.loads(short[mode+".json"])
        if spec!={"plugins":[dict(key="q38_weave",module="tw_live",files=SITE,
                    env={"Q38_WEAVE_MODE":mode,"Q38_WEAVE_DIR":"$TRACE"})]}:
            raise ValueError("five-file registration drift")
    result = {k:v for k,v in short.items() if k!=MANIFEST}
    for name,pin in Q64.items():
        data = edit(long[name],json.dumps(TW),json.dumps(SITE))
        if sha(data)!=pin:
            raise ValueError("Q64 ABI drift "+name)
        compile(data,name,"exec")
        result[name] = data
    doc.update(scope="Q32 and Q64 diagnostics",stack22_parent=Q32,
               stack64_generator=sha(read_source(Path(__file__),lf=True)),
               files={k:sha(v) for k,v in result.items()})
    result[MANIFEST] = (json.dumps(doc,sort_keys=True,indent=2)+"\n").encode()
    return result


def render(parent):
    parent = Path(parent)
    return compose(stack.render(parent),stack.alt.render(parent))


# Reuse the frozen deployment writer, including exclusive creation, manifest
# last, byte-for-byte reopening and rejection of unexpected imports.
deploy = FunctionType(stack.alt.deploy.__code__,dict(vars(stack.alt),render=render))


def proof(owner,output,doc):
    receipt = stack.alt.proof(owner,output,doc)
    plan = json.loads(read_source(owner/"candidate"/"ENTRY_PLAN.json"))
    pins = doc["files"]
    if (plan["baseline"]!="q64cap-A-natural02.yGux2Bo8" or plan["arm"]!="B"
            or plan["verification"] is not None or plan["formal_comparison"] is not False
            or plan["launcher_sha"]!=Q64["q64_live.py"] or plan["auditor_sha"]!=Q64["q64_audit.py"]
            or plan["mp_sha"]!=pins["mp_run.py"] or plan["input_override"]!=[32768,65536]):
        raise ValueError("not a Q64 verify owner")
    return receipt


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("build","check","proof"))
    p.add_argument("parent",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--owner",type=Path)
    args = p.parse_args()
    if (args.action=="proof")!=bool(args.owner):
        p.error("proof requires a verification owner")
    doc = deploy(args.parent,args.output,args.action=="build")
    if args.owner:
        doc = proof(args.owner,args.output,doc)
    print(json.dumps(doc,sort_keys=True,allow_nan=False))
