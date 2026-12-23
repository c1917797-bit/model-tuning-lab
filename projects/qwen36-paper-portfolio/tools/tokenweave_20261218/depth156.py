"""Reopen S154 on yyp with S62's block transition check, without changing its verdict."""
import json
from pathlib import Path
import subprocess as sp
import sys

import depth62
import state154 as s
from state154 import check

STAGE="tw154-state.TZ3lGMOJ"
PIN="fd72cc44ffec2033aafcfcf1a6960a8c12104c0a08892ccc07550a261bcde89d"
ENV="vllm-ascend030-runtime.ZmIQP1Jk"
RUNTIME = {
    "patch/worker/patch_mamba_utils.py":"a54ad360d5e377e19b50e6bf8bd467fca4ea6e8b330f5f88b1ae99c963b29ec6",
    "worker/model_runner_v1.py":"7fdd01b9e77c69a93282a7ca8e63bd80f30b3781e85a62369264efd5c312f75e",
    "ops/triton/mamba/postprocess.py":"e9c7343b8b4dca0efd0c9372fbb10bc65132269c0d078a9ab780296770a5ae9b",
}


def read(p):
    return json.loads(p.read_bytes())


def binding():
    home=s.HOME
    check(home.name==STAGE and s.digest(home/"launch.sha256")==PIN and
          s.digest(depth62.__file__)=="2f0323b4e992e3d9a64c8faf2d5dee7dc4066203c072a7e22a79acdb79d80d50",
          "stage or S62")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=home,check=True)
    check(s.pair_plan()[1]==read(home/"plan.json"),"deployment")
    return home


def reopen(role):
    home=s.HOME
    name=role+".json"
    planned=read(home/name)
    owner,=s.D.parent.glob(s.TAGS[role]+".*")
    check(owner.name==planned["owner"] and read(owner/"exit_code")==0,"owner")
    for listing in (owner/"SHA256SUMS",home/(role+".evidence")):
        sp.run(["sha256sum","--quiet","-c",str(listing)],cwd=owner,check=True)
    root=owner/role
    py=Path(read(root/"ENTRY_PLAN.json")["argv"][0])
    check(py.name=="exact-image-python" and py.parent.name==ENV,"runtime")
    runtime=py.parent/"exact-image-bundle/rootfs/vllm-workspace/vllm-ascend/vllm_ascend"
    for src,pin in RUNTIME.items():
        check(s.digest(runtime/src)==pin,"source "+src)
    data=s.audit(owner,role)
    check(s.summary(data)==planned,"original audit")
    depth=depth62.audit(root,data["sample"]["arm"],data["cache"])
    summary={k:v for k,v in depth.items() if k!="ranks"}
    summary.update(original=s.digest(home/name),inventory=s.digest(home/(role+".evidence")),
                   direct=data["direct"],same=data["same"])
    return data,summary


def first_change(a,b):
    # Batch digests cannot identify an individual failing request.
    x,y=[z["sample"]["arm"]["layout"] for z in (a,b)]
    for i,(l,r) in enumerate(zip(x,y)):
        if l!=r:
            return dict(step=i+1,field="layout")
        pairs=[(p[i],q[i]) for p,q in zip(a["cache"]["ranks"],b["cache"]["ranks"],strict=True)]
        if any((p.layout,p.mode,p.depths)!=(q.layout,q.mode,q.depths) for p,q in pairs):
            return dict(step=i+1,field="metadata")
        if all(p.states==q.states for p,q in pairs):
            continue
        for j,(layer,kind) in enumerate(s.cache.LAYERS):
            z=slice(j*32,(j+1)*32)
            ranks=[k for k,(p,q) in enumerate(pairs) if p.states[z]!=q.states[z]]
            if ranks:
                return dict(step=i+1,field=kind,layer=layer,ranks=ranks,requests=len(l),
                            query_rows=sum(row[2] for row in l),batch_digest=True)
        raise ValueError("unaccounted digest")
    if len(x)!=len(y):
        return dict(step=min(len(x),len(y))+1,field="length")
    return None


def main(paired):
    home=binding()
    a,da=reopen("Aobs")
    evidence=dict(A=da,formal=False,lossless=False,free_pair=False,timing_credit=False)
    if paired:
        b,db=reopen("Bobs")
        pair=s.compare(a,b)
        check(read(home/"compare.json")==pair,"original comparison")
        first=first_change(a,b)
        check(bool(first)==bool(pair["cache"]["differences"]),"write inventory")
        evidence.update(B=db,original=pair,first_write_difference=first,
                        all_depth_changes_explained=da["ok"] and db["ok"],
                        active_write_digests_equal=first is None)
    print(json.dumps(evidence,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    check(sys.argv[1:] in (["native"],["pair"]),"mode")
    main(sys.argv[1]=="pair")
