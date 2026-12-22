"""Private request-22, TP4 layer-zero diagnostic on the sealed Q64 inputs.

Use the same CLI as reduce34.py. Each arm rolls its own convolution and FLA
state from the uncached prefix. Other requests' rows are zero controls. Only
12 positions have live reference values. No reconstructed tensor is saved.
"""
import argparse
from datetime import timedelta
from functools import lru_cache
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from types import FunctionType

import reconstruct34 as r
from record34 import check, digest, payload
from reduce34 import sha

HERE = Path(__file__).resolve().parent
SOURCES = ("replay36.py","replay36_owner.sh","prefix36.py","record36.py","reduce34.py",
           "record34.py","reconstruct34.py","embed24.py","conv24.py","tw_capture.py")
ARCHIVE = "7aec73f75495edcfccb8b5d4ba7d8a7e036608afa94b06769e8e020bb81ddd2a"
ARMS = ("A","B")
LENGTH = 65536
ANCHORS = [0,*range(7167,LENGTH,7168),65408,65535]
WIDTH = dict(norm_in=5120,qkv=2560,z=1536,ba=24,q=512,k=512,v=1536,g=12,beta=12,
             fla=1536,x=1536,local=5120,reduced=5120)
CONTROLS = ("flat_local","flat_reduced")
OBS = dict(x="inputs",local="local_sums",reduced="reduced")


def valid(h):
    return type(h) is str and re.fullmatch("[0-9a-f]{64}",h) is not None


@lru_cache(maxsize=32)
def order(n):
    """Three pieces of the sealed tri21 permutation, plus logical -> packed."""
    check(type(n) is int and 7168<=n<=8064 and n%2==0,"split height")
    k = (n+576)//1152*384
    m = k//12
    first = [(j*n+11)//12+i+off for off in (0,m) for j in range(12) for i in range(m)]
    rest = sorted(set(range(n)).difference(first))
    rows = first+rest
    check(sorted(rows)==list(range(n)),"nonbijective split")
    inv = [None]*n
    for i,j in enumerate(rows):
        inv[j] = i
    return (first[:k],first[k:],rest),inv


def height(b):
    return b["total"] if b["split"] else b["native_height"]


def point(b,pos):
    row = b["offset"]+pos-b["start"]
    if not b["split"]:
        return 0,row,height(b)
    pieces,inv = order(height(b))
    k = len(pieces[0])
    piece = min(2,inv[row]//k)
    return piece,inv[row]-piece*k,len(pieces[piece])


def validate(case):
    check(case["key"]=="request-22" and case["anchors"]==ANCHORS,"wrong request")
    pos = case["positions"]
    check(len(pos)==32 and pos==sorted(set(pos)) and pos[0]==14915 and
          all(type(i) is int and i<LENGTH and i not in ANCHORS for i in pos),"K64 forecast")
    for arm in ARMS:
        blocks = case["blocks"][arm]
        ref = case["observations"][arm]
        check([v["q"] for v in blocks]==[7168]*9+[896,128] and
              set(ref)==set(map(str,ANCHORS)),"incomplete case")
        end = step = 0
        for b in blocks:
            s,n,o,m = (b[k] for k in ("start","q","offset","total"))
            check(all(type(b[k]) is int for k in ("start","q","offset","total","step","slot","width"))
                  and b["step"]>step and 0<=b["slot"]<b["width"] and s==end and n>=3
                  and 0<=o<=m-n and type(b["split"]) is bool and
                  (not b["split"] or arm=="B" and b["native_height"] is None)
                  and type(height(b)) is int and m<=height(b)<=8064
                  and b["geometry_source"] in ("target","other_request"),"unmeasured block")
            end,step = s+n,b["step"]
            check(b["anchors"]==[p for p in ANCHORS if s<=p<end],"incomplete anchors")
            for p in b["anchors"]:
                v = ref[str(p)]
                piece,j,h = point(b,p)
                check(v["loc"]==dict(step=step,slot=b["slot"],row=o+p-s,start=s,q=n,total=m,
                                      split=b["split"],length=h,piece=piece,local=j),"anchor geometry")
                check(len(v["inputs"])==len(v["local_sums"])==4 and
                      all(valid(x) for x in v["inputs"]+v["local_sums"]+[v["reduced"]]) and
                      all(v[k]==case["observations"]["A"][str(p)][k] for k in OBS.values()),
                      "anchor digests")
        check(end==LENGTH,"prefix coverage")
    a,b = (case["blocks"][k] for k in ARMS)
    check(all((x["start"],x["q"])==(y["start"],y["q"]) for x,y in zip(a,b))
          and any(y["split"] for y in b),"paired boundaries")


def inputs(path):
    raw = path.read_bytes()
    check(not path.is_symlink() and digest(raw)==ARCHIVE,"private archive")
    case = json.loads(raw)
    validate(case)
    pairs = [payload(Path(case["paths"][s])) for s in ARMS]
    check(case["path"]==case["paths"]["A"] and case["sha"]==pairs[0][0] and
          all(case["hashes"][s]==pair[0] for s,pair in zip(ARMS,pairs)) and
          pairs[0][1]==pairs[1][1],"prompt drift")
    return case,pairs[0][1]


def pins():
    return {f:sha(HERE/f) for f in SOURCES}


def pin(doc):
    return digest(json.dumps(doc,sort_keys=True,allow_nan=False).encode())


def plan(path):
    inputs(path)
    cfg = dict(archive=ARCHIVE,key="request-22",pins=pins(),model=r.manifest(),
               ranks=[2,3,4,5],tp=4,repeat="each reduction",formal=False)
    return dict(cfg,pin=pin(cfg))


def setup(t,rank,model):
    # Reuse the pinned rank loader unchanged. Only the private callback is
    # different. The public first-block helper would discard both states.
    fn = r.setup
    def expose(t,m,weights,meta,gdn,gate,wo,*_):
        return m,weights,meta,gdn,gate,wo
    local = FunctionType(fn.__code__,dict(fn.__globals__,_block=expose))
    return local(t,rank,model)(None,None,None,None)


def project(t,dist,m,wo,act,split):
    """Do the actual O GEMMs and in-place BF16 sums. Undo packing only after."""
    n = len(act)
    if split:
        pieces,inv = order(n)
        def select(ids):
            return t.tensor(ids,dtype=t.long,device=act.device)
        xs = [act.index_select(0,select(ids)) for ids in pieces]
        index = select(inv)
        def restore(v):
            return t.cat(v,dim=0).index_select(0,index)
    else:
        xs = [act]
        def restore(v):
            return v[0]
    local,sums,repeats = [],[],[]
    for x in xs:
        y = m.gemm(x,wo,None)
        check(tuple(y.shape)==(len(x),5120) and y.dtype==t.bfloat16 and
              y.device==act.device and y.is_contiguous(),"local O ABI")
        local.append(y)
        for group in (sums,repeats):
            value = y.clone()
            dist.all_reduce(value)
            group.append(value)
    return tuple(restore(v) for v in (local,sums,repeats))


def block(t,dist,loaded,prompt,b,previous):
    m,weights,meta_builder,gdn,gate,wo = loaded
    start,n,o,total = b["start"],b["q"],b["offset"],height(b)
    check((previous is None)==(start==0),"state initialization")
    x = m.project(prompt[start:start+n],offset=o,total=total)
    conv_in = None if previous is None else previous[0].clone()
    c = r.conv24.replay(x["qkv"].contiguous(),x["b"].contiguous(),
                        x["a"].contiguous(),conv_in,weights)
    dev = x["qkv"].device
    meta = meta_builder(None,t.tensor([0,n],device="cpu",dtype=t.int64),dev,
                        build_device_metadata=False)
    initial = (t.zeros((1,12,128,128),device=dev,dtype=t.float32)
               if previous is None else previous[1])
    kernel = gdn._get_fla_gdn_prefill_op()
    check(kernel is not None,"native FLA unavailable")
    out,last = gdn.DeviceOperator.fla_gdn_prefill(
        q=c["q"],k=c["k"],v=c["v"],g=c["g"],beta=c["beta"],
        initial_state=initial.clone(),scale=128**-0.5,prebuilt_meta=meta,fused_fwd=kernel)
    check(tuple(out.shape)==(1,n,12,128) and out.dtype==t.bfloat16 and
          last.shape==initial.shape and last.dtype==t.float32,"FLA ABI")
    target = slice(o,o+n)
    core = out.new_zeros((total,12,128))
    z = out.new_zeros((total,12,128))
    core[target].copy_(out[0])
    z[target].copy_(x["z"].reshape(n,12,128))
    act = gate(core.reshape(-1,128),z.reshape(-1,128)).reshape(total,1536)
    check(act.dtype==t.bfloat16 and act.is_contiguous(),"gate ABI")
    local,reduced,repeat = project(t,dist,m,wo,act,b["split"])
    v = {k:x[k] for k in ("norm_in","qkv","z","ba")}
    v.update({k:c[k][0] for k in ("q","k","v","g","beta")})
    v.update(fla=out[0],x=act[target],local=local[target],reduced=reduced[target],
             repeat=repeat[target],fla_in=initial,conv_in=conv_in,
             fla_last=last.clone(),conv_last=c["conv_out_state"].clone())
    if b["split"]:
        y,s,re = project(t,dist,m,wo,act,False)
        v.update(flat_local=y[target],flat_reduced=s[target],flat_repeat=re[target])
    return v,(v["conv_last"],v["fla_last"])



def words(t,v,n,w):
    """Bounded host comparison of the actual bits, including signed zeros."""
    import numpy as np
    check(v.dtype in (t.bfloat16,t.float32) and v.numel()==n*w,"word ABI")
    cpu = v.detach().cpu().contiguous().reshape(n,w)
    if v.dtype==t.bfloat16:
        a,mask = cpu.view(t.int16).numpy().view(np.uint16),0x7f80
    else:
        a,mask = cpu.view(t.int32).numpy().view(np.uint32),0x7f800000
    for i in range(0,n,512):
        check(not ((a[i:i+512]&mask)==mask).any(),"nonfinite word")
    return a


def fingerprint(array):
    return digest(memoryview(array).cast("B"))


def contrast(a,b,start,forecast):
    import numpy as np
    check(a.dtype==b.dtype and a.shape==b.shape,"different word ABI")
    hashes = [fingerprint(v) for v in (a,b)]
    ids,first,count = [],None,0
    if hashes[0]!=hashes[1]:
        for i in range(0,len(a),512):
            diff = a[i:i+512]!=b[i:i+512]
            rows = np.flatnonzero(diff.any(axis=1))
            if len(rows) and first is None:
                first = [start+i+int(rows[0]),int(np.flatnonzero(diff[rows[0]])[0])]
            ids.extend((rows+i+start).tolist())
            count += int(np.count_nonzero(diff))
    return dict(hashes=hashes,words=count,rows=len(ids),first=first,
                forecast=sorted(set(ids).intersection(forecast)),examples=ids[:32])


def observe(t,a,b,chunk,forecast):
    s,n = chunk["start"],chunk["q"]
    comp,anchors,state,repeat = {},{k:{} for k in ARMS},{},{}
    for field,w in WIDTH.items():
        left,right = [words(t,v[field],n,w) for v in (a,b)]
        comp[field] = contrast(left,right,s,forecast)
        if field in OBS:
            for tag,arr in zip(ARMS,(left,right)):
                for p in chunk["anchors"]:
                    anchors[tag].setdefault(str(p),{})[field] = fingerprint(arr[p-s])
        if "flat_"+field in b:
            flat = words(t,b["flat_"+field],n,w)
            comp["flat_"+field] = contrast(right,flat,s,forecast)
            del flat
        del left,right
    for tag,v in zip(ARMS,(a,b)):
        repeat[tag] = fingerprint(words(t,v["repeat"],n,5120))
        state[tag] = {}
        for name,w in (("conv",3*2560),("fla",12*128*128)):
            for kind in ("in","last"):
                f = name+"_"+kind
                state[tag][f] = None if v[f] is None else fingerprint(words(t,v[f],1,w))
    if "flat_repeat" in b:
        repeat["Bflat"] = fingerprint(words(t,b["flat_repeat"],n,5120))
    return dict(start=s,q=n,compare=comp,anchors=anchors,state=state,repeat=repeat)


def run(opt):
    import tw_capture
    rank = int(os.environ["LOCAL_RANK"])
    check(0<=rank<4 and int(os.environ["RANK"])==rank and
          os.environ["WORLD_SIZE"]==os.environ["LOCAL_WORLD_SIZE"]=="4" and
          os.environ["ASCEND_RT_VISIBLE_DEVICES"]=="0,1,2,3" and
          os.environ["HCCL_DETERMINISTIC"]=="true" and
          os.environ["TORCHELASTIC_RESTART_COUNT"]=="0","world")
    check(opt.out==Path(os.environ["QWEN_RUN_EVIDENCE"]).resolve()/"results"
          and not opt.out.is_symlink() and not opt.out.stat().st_mode&0o077,"owner")
    cfg = json.loads(opt.plan.read_bytes())
    check(cfg.pop("pin")==opt.pin==pin(cfg) and cfg["pins"]==pins() and
          cfg["archive"]==ARCHIVE and cfg["ranks"]==[2,3,4,5],"plan or source drift")
    case,ids = inputs(opt.archive)
    import torch as t
    import torch_npu
    from torch import distributed as dist
    from vllm_ascend.utils import bootstrap_custom_op_env,enable_custom_op
    bootstrap_custom_op_env()
    t.set_num_threads(1)
    t.npu.set_device(rank)
    check(tw_capture.physical(rank)==rank+2,"physical mapping")
    enable_custom_op()
    loaded = setup(t,rank,cfg["model"])
    dist.init_process_group("hccl",init_method="env://",timeout=timedelta(seconds=180))
    try:
        check(dist.get_rank()==rank and dist.get_backend()=="hccl" and dist.get_world_size()==4,"hccl")
        with t.inference_mode(),(opt.out/f"rank-{rank}.jsonl").open("x",buffering=1) as log:
            head = dict(rank=rank,physical=rank+2,pid=os.getpid(),pin=opt.pin,
                        torch=str(t.__version__),torch_npu=str(torch_npu.__version__),
                        stack=[version(k) for k in ("vllm","vllm-ascend")],hccl="true")
            print(json.dumps(head,sort_keys=True),file=log)
            prev = dict.fromkeys(ARMS)
            for x,y in zip(case["blocks"]["A"],case["blocks"]["B"]):
                a,prev["A"] = block(t,dist,loaded,ids,x,prev["A"])
                b,prev["B"] = block(t,dist,loaded,ids,y,prev["B"])
                v = observe(t,a,b,x,case["positions"])
                print(json.dumps(v,sort_keys=True,allow_nan=False),file=log)
                del a,b
    finally:
        dist.destroy_process_group()


def verify_delta(v,s,n,w,forecast):
    count,size = v["words"],v["rows"]
    check(len(v["hashes"])==2 and all(valid(h) for h in v["hashes"])
          and type(count) is int and type(size) is int and 0<=size<=n and size<=count<=w*size
          and (size==0)==(v["hashes"][0]==v["hashes"][1]),"word count")
    ids,hit = v["examples"],v["forecast"]
    check(ids==sorted(set(ids)) and len(ids)==min(32,size) and hit==sorted(set(hit))
          and all(type(i) is int and s<=i<s+n for i in ids+hit)
          and all(i in forecast for i in hit) and len(hit)<=size
          and [i for i in ids if i in forecast]==[i for i in hit if i in ids]
          and (size>32 or set(hit)<=set(ids)),"row coverage")
    a = v["first"]
    check((a is None and size==0) or (size and len(a)==2 and a[0]==ids[0]
          and type(a[1]) is int and 0<=a[1]<w),"first word")


def judge(case,docs,expected):
    validate(case)
    check(len(docs)==4,"rank coverage")
    blocks = case["blocks"]
    forecast = case["positions"]
    versions = {k:docs[0][0][k] for k in ("torch","torch_npu","stack")}
    check(len(versions["stack"])==2 and all(v.startswith("0.30.0") for v in versions["stack"]),
          "stack")
    check(len(set(d[0]["pid"] for d in docs))==4,"worker identity")
    failures,controls,summary = [],{},[]
    metrics = {k:dict(first=None,rows=0,words=0,forecast=[]) for k in (*WIDTH,*CONTROLS)}
    initial = digest(bytes(12*128*128*4))
    def score(key,ok,rank,s):
        if ok:
            controls[key] = controls.get(key,0)+1
        else:
            failures.append([key,rank,s])
    for i,doc in enumerate(docs):
        h = doc[0]
        check(len(doc)==1+len(blocks["A"]) and (h["rank"],h["physical"],h["hccl"],h["pin"])==(i,i+2,"true",expected)
              and all(h[k]==v for k,v in versions.items()),"rank or owner")
    for j,(x,y) in enumerate(zip(blocks["A"],blocks["B"]),1):
        s,n = x["start"],x["q"]
        split = y["split"]
        fields = list(WIDTH)+(list(CONTROLS) if split else [])
        item = dict(start=s,q=n,split=split,first={},state_changes=[])
        for i,doc in enumerate(docs):
            v = doc[j]
            comp = v["compare"]
            check((v["start"],v["q"])==(s,n) and set(comp)==set(fields)
                  and set(v["anchors"])==set(v["state"])==set(ARMS)
                  and set(v["repeat"])==({"A","B","Bflat"} if split else set(ARMS)),
                  "block coverage")
            for arm,side in enumerate(ARMS):
                obs = v["anchors"][side]
                check(set(obs)==set(map(str,x["anchors"])),"incomplete observed rows")
                for p,a in obs.items():
                    ref = case["observations"][side][p]
                    check(set(a)==set(OBS),"anchor fields")
                    for k,label in OBS.items():
                        h = ref[label] if k=="reduced" else ref[label][i]
                        score(side+"_"+k,a[k]==h,i,int(p))
                state = v["state"][side]
                for kind in ("conv","fla"):
                    prev = doc[j-1]["state"][side][kind+"_last"] if s else (
                        initial if kind=="fla" else None)
                    check(valid(state[kind+"_last"]) and state[kind+"_in"]==prev,
                          "noncontiguous carry")
                score("repeat",v["repeat"][side]==comp["reduced"]["hashes"][arm],i,s)
            for k in ("conv_last","fla_last"):
                if v["state"]["A"][k]!=v["state"]["B"][k]:
                    item["state_changes"].append([k,i])
            if split:
                score("repeat",v["repeat"]["Bflat"]==comp["flat_reduced"]["hashes"][1],i,s)
                for field in ("local","reduced"):
                    check(comp["flat_"+field]["hashes"][0]==comp[field]["hashes"][1],
                          "control linkage")
            for k in fields:
                w = WIDTH[k.removeprefix("flat_")]
                delta = comp[k]
                verify_delta(delta,s,n,w,forecast)
                if k in ("reduced","flat_reduced") and i:
                    score("replicas",delta==docs[0][j]["compare"][k],i,s)
                    continue
                m = metrics[k]
                m["words"] += delta["words"]
                m["rows"] += delta["rows"]
                m["forecast"].extend(delta["forecast"])
                if delta["first"] is not None:
                    val = delta["first"]+[i]
                    if k not in item["first"] or val<item["first"][k]:
                        item["first"][k] = val
                    if m["first"] is None or val<m["first"]:
                        m["first"] = val
                if k=="reduced":
                    item["reduced_examples"] = delta["examples"]
        summary.append(item)
    for m in metrics.values():
        m["forecast"] = sorted(set(m["forecast"]))
    split_rows = sum(x["q"] for x in blocks["B"] if x["split"])
    return dict(request="request-22",layer=0,prompt_rows=LENGTH,split_control_rows=split_rows,
                checks=controls,failures=failures,reconstruction_valid=not failures,
                full_equal=not failures and not any(metrics[k]["words"] for k in WIDTH)
                           and not any(it["state_changes"] for it in summary),
                split_control_equal=not failures and not any(metrics[k]["words"] for k in CONTROLS),
                forecast_rows=forecast,metrics=metrics,blocks=summary,versions=versions,
                scope="Other rows zero, isolated FLA. Only 12 historical anchors per arm. "
                      "First=[zero-based logical row,column,rank]. Before SUM, count per rank. "
                      "After SUM, count once. flat_* contrasts B split to B unsplit at identical M.",
                formal=False,numerical_approval=False,causal_attribution=False,accuracy=False)


def audit(archive,expected,out):
    cfg = plan(archive)
    check(cfg["pin"]==expected and (out.parent/"exit_code").read_text().strip()=="0","owner or cfg")
    check(not out.is_symlink() and out.name=="results" and not out.stat().st_mode&0o077,"permissions")
    files = [out/f"rank-{i}.jsonl" for i in range(4)]
    check(set(out.iterdir())==set(files),"receipt files")
    hashes = [sha(f) for f in files]
    docs = [[json.loads(line) for line in f.read_bytes().splitlines()] for f in files]
    check(hashes==[sha(f) for f in files],"unstable receipts")
    result = judge(inputs(archive)[0],docs,expected)
    return dict(result,pin=expected,receipts=hashes)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("results",type=Path,nargs="?")
    cli.add_argument("--out",type=Path)
    cli.add_argument("--plan",type=Path)
    cli.add_argument("--pin")
    opt = cli.parse_args()
    if opt.out:
        check(opt.pin and opt.plan and not opt.results,"worker arguments")
        run(opt)
    else:
        check(bool(opt.results)==bool(opt.pin) and not opt.plan,"plan or audit")
        v = audit(opt.archive,opt.pin,opt.results) if opt.results else plan(opt.archive)
        print(json.dumps(v,sort_keys=True,allow_nan=False))
        if opt.results and not v["reconstruction_valid"]:
            raise SystemExit(2)
