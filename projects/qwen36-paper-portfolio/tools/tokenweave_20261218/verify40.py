"""Regenerate the original three sealed programs. Audit only, no devices.

python3 -B verify40.py "$D"
"""
from hashlib import sha256
import json
from pathlib import Path
import sys
import local40 as base

HERE=Path(__file__).resolve().parent
PINS = (
    ("tw40-l0r0.physical-2.HTtuSZzZ",
     "1d93c4aaa489676d5dc307bc85fec74b70fc7405ef225a9894913cef4d8a885f",
     "a37de1a2ec43936ab08a17f85e832df2134e67cb8b4004b06f8309c42e1400ca",
     "7a5732aaee29055e5ce2a64642ac4aa14f1e26ac71d677c38acb3886add37805",
     "b306a5554e08a6214ccee1a15fa342d8d02da99b64785a7583f6e557593ead97"),
    ("tw40-l0shape.physical-2.UYXWM94a",
     "5f0a43d766c26c34ad1603f01915a413464564402369ad8ebc8fc962aa4d81a2",
     "92457fb2ff49b8a7766cce3b0f158ed8e4e87926033625c8a1606f39318f9dfd",
     "ea54137fe84a019ce7d5fd28d5a8e29d42e5e46ac11452623e8337433194206b",
     "485e86fd2dc65b1281acb236ac0f55394794ac1eea931f74e424602e066c3875"),
    ("tw40-l0tile.physical-2.3oOISeqp",
     "8ddc350b2cdbcfc86a00c9fc4d239dcd9a9a03070d85a4b8f1ec07198b757483",
     "1da2d193045ba87978286cf2456ba372099a68c7f8c5c8a175286d4fcda0e174",
     "78063fd070c4b81b65611a028e7c8bc81aac895f68d38b0bbe6d72784267626f",
     "cfbee8d59457c82b3ddedc011c46c888b36c4a7fbdb13410da5048e1866eafe9"),
)


def change(s, match, replacement):
    base.require(s.count(match)==1, "unexpected intervention site")
    return s.replace(match,replacement)


def render():
    s = (HERE/"local40.py").read_text(encoding="utf-8")
    owner = (HERE/"local40_owner.sh").read_text(encoding="utf-8")
    versions=[s]
    s = change(s, "def compare(t,r,models,ids,blocks,anchors):",
               "def recalc(t,m,x,b,policy):\n    n,o=b[\"q\"],b[\"offset\"]\n    if policy==\"pack\": o=0\n    z=x[\"norm_in\"].new_zeros((8064,5120))\n    z[o:o+n].copy_(x[\"norm_in\"])\n    v=m.gemm(z,m.weights[\"ba\"],None)[o:o+n]\n    x.update(ba=v,b=v[:,:12],a=v[:,12:])\n\ndef compare(t,r,models,ids,blocks,anchors,policy):")
    s = change(s, "    scope=dict(r.block.__globals__,project=local)",
               "    if policy != \"native\":\n        s=s.replace(\"    conv_in =\", \"    recalc(t,m,x,b,policy)\\n    conv_in =\")\n    scope=dict(r.block.__globals__,project=local,recalc=recalc,policy=policy)")
    s = change(s, "    while offset<65536:",
               "    matched=0\n    while offset<65536:")
    s = change(s, "                require(sig==h,\"failed independent anchor at \"+str(p))",
               "                matched+=int(sig==h)\n                require(sig==h or policy!=\"native\",\"failed independent anchor at \"+str(p))")
    s = change(s, "    return dict(rows=offset,delta=delta,postgate_and_local_anchor_pairs=checked,",
               "    return dict(rows=offset,delta=delta,postgate_and_local_anchor_pairs=checked,matched=matched,")
    s = change(s, "        out=compare(t,r,models,ids,blocks,anchors)",
               "        out={p:compare(t,r,models,ids,blocks,anchors,p) for p in (\"native\",\"keep_offset\",\"pack\")}")
    versions.append(s)
    s = change(s, "    if policy==\"pack\": o=0",
               "    if policy==\"aligned\": o=b[\"start\"]%512\n    if policy==\"tiled\": o=b[\"start\"]%512")
    s = change(s, "    v=m.gemm(z,m.weights[\"ba\"],None)[o:o+n]",
               "    if policy==\"tiled\":\n        v=t.cat([m.gemm(s,m.weights[\"ba\"],None) for s in z[:((o+n+511)//512)*512].split(512)])[o:o+n]\n    else:\n        v=m.gemm(z,m.weights[\"ba\"],None)[o:o+n]")
    s = change(s, "        out={p:compare(t,r,models,ids,blocks,anchors,p) for p in (\"native\",\"keep_offset\",\"pack\")}",
               "        out={p:compare(t,r,models,ids,blocks,anchors,p) for p in (\"native\",\"aligned\",\"tiled\")}")
    versions.append(s)
    out = []
    for source,(_,_,_,pin,entry) in zip(versions,PINS):
        script=owner.replace(PINS[0][3],pin)
        base.require(sha256(source.encode()).hexdigest()==pin and
                     sha256(script.encode()).hexdigest()==entry,"renderer drift")
        out.append((source,script))
    return out


def evaluate(row):
    base.require(row["rows"]==65536 and row["postgate_and_local_anchor_pairs"]==12
                 and set(row["delta"])==set(base.FIELDS),"incomplete replay")
    for r in row["delta"].values():
        n=r["rows"]
        base.require(type(n) is int and 0<=n<=65536 and
                     (r["first"] is None if n==0 else
                      type(r["first"]) is int and 0<=r["first"]<=65536-n),
                     "invalid difference count/index")
    same = all(not v["rows"] for v in row["delta"].values())
    tails = row["final_conv_equal"] and row["final_fla_equal"]
    matched = row["matched"]
    base.require(type(matched) is int and 0<=matched<=12,"invalid anchor count")
    return dict(local_invariant=bool(same and tails), observed_matches=matched,
                selected_anchors_passed=matched==12, admission=False)


def audit(d):
    render()
    import subprocess
    w=d/"tw40-l0.EJVCpQh7"
    cfgs={}
    raw={}
    for i, (name,manifest,dump,pin,entry) in enumerate(PINS):
        root=d.parent/name
        here=w/("","split","fixed")[i]
        base.raw(here/"local40.py",pin)
        base.raw(here/"local40_owner.sh",entry)
        base.require(not root.is_symlink() and (root/"exit_code").read_text().strip()=="0"
                     and json.loads((root/"physical-mapping.json").read_bytes())==
                     dict(physical=2,logical=0,visible_count=1),"owner or physical mapping")
        base.raw(root/"SHA256SUMS",manifest)
        subprocess.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=root,check=True)
        a=json.loads(base.raw(root/"layer.json",dump).splitlines()[-1])
        base.require(a["source"]==pin and a["key"]=="request-23" and a["rank"]==a["layer"]==0
                     and a["physical"]==2 and a["no_collectives"] and not a["TP4"]
                     and not a["formal"] and not a["full_state"] and a["prompt"]==65536
                     and a["stack"]==["0.30.0+empty","0.30.0"] and a["torch_npu"]=="2.10.0.post7"
                     and [x[1] for x in a["starts"]]==[7168,4480], "runtime binding")
        if not i:
            raw={k:a[k] for k in ("delta","rows","final_conv_equal","final_fla_equal",
                                   "postgate_and_local_anchor_pairs")}
            raw["matched"]=12
            cfgs["native"]=raw
            starts=a["starts"]
        else:
            base.require(a["native"]==raw and a["starts"]==starts,"native repeat")
            for tag in (("keep_offset","pack") if i==1 else ("aligned","tiled")):
                cfgs[tag]=a[tag]
    return dict(outcomes={k:evaluate(v) for k,v in cfgs.items()},results=cfgs,
                native_repeats=3,rank=0,physical=2,single=True,model_passed=False,
                formal=False,throughput_claim=False)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]).resolve(strict=True)),sort_keys=True))
