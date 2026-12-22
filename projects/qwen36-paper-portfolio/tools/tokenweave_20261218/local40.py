"""Local TP rank 0, no collective. Re-run two historical native chunk layouts.
All values stay in the original environment. Report counts only.
"""
import json
import os
from pathlib import Path
import sys
import inspect
from hashlib import sha256
from importlib.metadata import version
import struct

OWNERS = ("tw22-na.SlzDKwOY","tw23-pa.Mv47P7yi")
REQ = "209d93d29bc7242638ba2122b34ba67153a961516a613913fe1c8461b61b2050"
PROJECTION = "d5772f13c7110daefd011fe3ad8f560fbf4a357df8ba849076240a5fbc54f04b"
PLAN = "938c7773204347a7eb4e67cc90f93ccf1a1073ef08fc8fa007b66b8513c57da8"
FIELDS = ("norm_in","qkv","z","ba","q","k","v","g","beta","fla","x","local")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def raw(f, pin):
    data=f.read_bytes()
    require(not f.is_symlink() and sha256(data).hexdigest()==pin, "seal "+f.name)
    return data


def prepare(d):
    wd=d/"tw19wd"
    sys.path.insert(0,str(wd))
    cfg=json.loads(raw(wd/"tw29-r36-plan.json",PLAN))
    for f,h in cfg["pins"].items():
        raw(wd/f,h)
    import replay36 as r
    require(r.pins()==cfg["pins"],"changed helpers")
    blocks=[]
    for name in OWNERS:
        root=d.parent/name/"Aobs"
        payload=json.loads(raw(root/"client/request-23/request.json",REQ))
        ids=payload["prompt"]
        require(len(ids)==65536,"length")
        key=sha256(struct.pack("<65536I",*ids)).hexdigest()
        trace=root/"q38_observe/sample-0.jsonl"
        index=(wd/(name+".evidence")).read_text().splitlines()
        digest,=[l[:64] for l in index if l.endswith("/Aobs/q38_observe/sample-0.jsonl")]
        _,*frames=raw(trace,digest).splitlines()
        pos=0
        chunks=[]
        for line in frames:
            rows=json.loads(line)["rows"]
            off=0
            for k,start,n,_ in rows:
                if k==key and start<65536:
                    require(start==pos and 0<n<=65536-start,"prompt span")
                    total=sum(x[2] for x in rows)
                    chunks.append(dict(offset=off,start=start,q=n,native_height=total,split=False))
                    pos+=n
                off+=n
        require(pos==65536 and len(chunks)==11,"native history")
        blocks.append(chunks)
    require([b[0]["q"] for b in blocks]==[7168,4480] and blocks[0][-1]==blocks[1][-1],
            "first or last chunk drift")
    anchors={}
    for line in raw(root/"q38_projection23/rank-0.jsonl",PROJECTION).splitlines()[1:]:
        data=json.loads(line)
        for e in data["samples"]:
            if e["key"]!=key:
                continue
            b,=[x for x in blocks[1] if x["start"]==e["start"]]
            require(not data["split"] and e["length"]==data["rows"]==b["native_height"] and
                    e["row"]==b["offset"]+e["pos"]-e["start"], "live anchor placement")
            anchors[e["pos"]]=(e["input"],e["before"])
    require(sorted(anchors)==r.ANCHORS,"known native anchors")
    return r,cfg["model"],ids,blocks,anchors


def local(t,dist,m,wo,act,split):
    require(not split and dist is None,"local only")
    return m.gemm(act,wo,None)


def compare(t,r,models,ids,blocks,anchors):
    import numpy as np
    # The pinned replay normally calls HCCL. Keep the native path through
    # local O only, returning no data for any collective or packed branch.
    s = inspect.getsource(r.block)
    s = s[:s.index('    if b["split"]:')] + s[s.index('    return v,'):]
    s = s.replace("local,reduced,repeat = project(", "local = project(")
    s = s.replace("reduced=reduced[target],","").replace("repeat=repeat[target],","")
    require("reduced" not in s and "repeat" not in s,"collective references")
    scope=dict(r.block.__globals__,project=local)
    exec(compile(s,"<rank0-block>","exec"),scope)
    block=scope["block"]
    def iterate(sequence):
        state=None
        for b in sequence:
            vals,state=block(t,None,models,ids,b,state)
            yield {k:r.words(t,vals[k],b["q"],r.WIDTH[k]) for k in FIELDS},state
    streams=[iter(iterate(b)) for b in blocks]
    pieces=[None,None]
    state=[None,None]
    pos=[0,0]
    offset=0
    delta={k:dict(first=None,rows=0) for k in FIELDS}
    checked=0
    while offset<65536:
        for i in range(2):
            if pieces[i] is None or pos[i]==len(pieces[i]["x"]):
                pieces[i],state[i]=next(streams[i])
                pos[i]=0
        n=min(len(v["x"])-p for v,p in zip(pieces,pos))
        require(n>0,"empty intersection")
        for field in FIELDS:
            a,b=(v[field][p:p+n] for v,p in zip(pieces,pos))
            require(a.shape==b.shape and a.dtype==b.dtype,"ABI mismatch")
            diff=np.flatnonzero(np.any(a!=b,axis=1))
            delta[field]["rows"]+=len(diff)
            if len(diff) and delta[field]["first"] is None:
                delta[field]["first"]=offset+int(diff[0])
        for p,h in anchors.items():
            if offset<=p<offset+n:
                j=pos[1]+p-offset
                sig=tuple(r.fingerprint(pieces[1][k][j]) for k in ("x","local"))
                require(sig==h,"failed independent anchor at "+str(p))
                checked+=1
        pos=[p+n for p in pos]
        offset+=n
    require(offset==65536 and checked==12,"coverage")
    tails=[]
    for x,y in zip(*state):
        require(x.shape==y.shape and x.dtype==y.dtype and
                bool(t.isfinite(x).all()) and bool(t.isfinite(y).all()),"tail ABI")
        tails.append(bool(t.equal(x.contiguous().view(t.uint8),y.contiguous().view(t.uint8))))
    return dict(rows=offset,delta=delta,postgate_and_local_anchor_pairs=checked,
                final_conv_equal=tails[0],final_fla_equal=tails[1])


def main():
    d=Path(sys.argv[1]).resolve(strict=True)
    r,pins,ids,blocks,anchors=prepare(d)
    require(sys.argv[2] in ("plan","run"),"mode")
    report=dict(key="request-23",prompt=65536,layer=0,rank=0,physical=2,
                starts=[[v["start"] for v in group] for group in blocks],
                source=sha256(Path(__file__).read_bytes()).hexdigest(),
                formal=False, TP4=False, full_state=False, no_collectives=True,
                unobserved_height_assumes_no_padding=True)
    if sys.argv[2]=="plan":
        print(json.dumps(report,sort_keys=True))
        return
    require(os.environ["ASCEND_RT_VISIBLE_DEVICES"]=="0","logical device restriction")
    import torch as t
    import torch_npu
    import tw_capture
    from vllm_ascend.utils import bootstrap_custom_op_env,enable_custom_op
    bootstrap_custom_op_env()
    t.set_num_threads(1)
    t.npu.set_device(0)
    require(tw_capture.physical(0)==2 and t.npu.device_count()==1,"physical mapping")
    enable_custom_op()
    stack=[version(k) for k in ("vllm","vllm-ascend")]
    require(stack==["0.30.0+empty","0.30.0"] and torch_npu.__version__=="2.10.0.post7","stack")
    with t.inference_mode():
        models=r.setup(t,0,pins)
        out=compare(t,r,models,ids,blocks,anchors)
    report.update(out,stack=stack,torch_npu=torch_npu.__version__)
    print(json.dumps(report,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
