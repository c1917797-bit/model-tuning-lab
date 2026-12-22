"""Q64 request-23, TP rank 0 only. Run under the local40 owner environment.

python3 -B cross40.py "$D" plan    # host only
python3 -B cross40.py "$D" run     # one physical device 2, logical 0

First letter = native g/beta source. Second letter = native FLA cuts.
BA, convolution and projections are never recut. Native controls are local
reconstructions. Only R has 12 independently observed post-gate/O anchors.
No generation, service timing, state writeback, collective or raw export.
"""
from hashlib import sha256
from importlib.metadata import version
import inspect
from itertools import combinations
import json
import os
from pathlib import Path
import sys

import local40 as base
from local40 import require


LOCAL = "7a5732aaee29055e5ce2a64642ac4aa14f1e26ac71d677c38acb3886add37805"
LISTS = ("ad72231ffc56dac52574b5230324440757b676b8cfde918f34fb093b903c7b32",
         "f5026ddf3f36ff703a15fde2d03b2ce3eec0c7ee86b44cb29e1ccc83b6268367")
OWNER = "tw40-l0r0.physical-2.HTtuSZzZ"
NATIVE = "a37de1a2ec43936ab08a17f85e832df2134e67cb8b4004b06f8309c42e1400ca"
ARMS = ("AA", "AR", "RA", "RR")
LENGTH = 65536


def geometry(seq, length):
    end = 0
    for b in seq:
        s,n,o,m = (b[k] for k in ("start","q","offset","native_height"))
        require(all(type(x) is int for x in (s,n,o,m)) and s == end and
                3 <= n <= m <= 8064 and 0 <= o <= m-n and b["split"] is False,
                "non-native or discontinuous interval")
        end += n
    require(end == length, "incomplete prompt")


def prepare(d):
    here = Path(__file__).resolve().parent
    require(Path(base.__file__).resolve() == here/"local40.py", "wrong helper")
    base.raw(here/"local40.py", LOCAL)
    for owner,pin in zip(base.OWNERS,LISTS):
        base.raw(d/"tw19wd"/(owner+".evidence"), pin)
    r,pins,ids,blocks,anchors = base.prepare(d)
    require(Path(r.__file__).resolve() == d/"tw19wd"/"replay36.py", "wrong replay")
    for seq in blocks:
        geometry(seq,LENGTH)
    path = d.parent/OWNER
    require(not path.is_symlink() and (path/"exit_code").read_text().strip() == "0",
            "native owner")
    prior = json.loads(base.raw(path/"layer.json",NATIVE).splitlines()[-1])
    require(prior["source"] == LOCAL and prior["starts"] ==
            [[b["start"] for b in seq] for seq in blocks] and
            prior["postgate_and_local_anchor_pairs"] == len(anchors) == 12 and
            prior["rows"] == LENGTH and prior["final_conv_equal"] and
            not prior["final_fla_equal"] and prior["delta"]["ba"]["rows"] == 83 and
            prior["delta"]["fla"]["rows"] == 42006, "native binding")
    return r,pins,ids,blocks,anchors,prior


def state_words(t,r,x):
    require(x.dtype == t.float32 and tuple(x.shape) == (1,12,128,128), "state ABI")
    return r.words(t,x,12,128*128)


def capture(t,r,models,ids,blocks,anchors,prior):
    """Observe the sealed local40 native computation at its single block return.

    Retain only the five inputs on device, BF16 reference FLA and boundary
    words on host. Do not retain full-height projections or raw model inputs.
    """
    import numpy as np
    data = {"A":[], "R":[]}
    def retain(seq,b,vals):
        side = "A" if seq is blocks[0] else "R"
        parts = data[side]
        require(seq is blocks["AR".index(side)] and seq[len(parts)] is b, "block order")
        n = b["q"]
        initial = state_words(t,r,vals["fla_in"])
        require(np.array_equal(initial,parts[-1]["last"]) if parts else not initial.any(),
                "native state discontinuity")
        part = dict(start=b["start"], qlen=n, last=state_words(t,r,vals["fla_last"]),
                    ref=r.words(t,vals["fla"],n,1536))
        for key in ("q","k","v","g","beta"):
            x = vals[key]
            shape = (n,12) if key in ("g","beta") else (n,12 if key=="v" else 4,128)
            require(tuple(x.shape)==shape and x.dtype==(t.float32 if key=="g" else t.bfloat16),
                    "input ABI "+key)
            part[key] = x
        parts.append(part)

    src = inspect.getsource(base.compare)
    site = "            vals,state=block(t,None,models,ids,b,state)"
    require(src.count(site)==1, "capture site")
    src = src.replace(site, site+"\n            retain(sequence,b,vals)")
    ns = dict(base.compare.__globals__, retain=retain)
    exec(compile(src,"<local40-native-observation>","exec"),ns)
    native = ns["compare"](t,r,models,ids,blocks,anchors)
    require(all(v==prior[k] for k,v in native.items()) and
            all(native["delta"][k]["rows"]==0 for k in ("norm_in","qkv","z","q","k","v"))
            and all(len(data[s])==len(seq) for s,seq in zip("AR",blocks)), "native replay drift")
    return data,native


def recut(t,r,source,target):
    """Copy only g/beta by absolute position into the original target ABI."""
    import numpy as np
    start = target["start"]
    end = start+target["qlen"]
    cursor = start
    out = {k:t.empty_like(target[k]) for k in ("g","beta")}
    runs = []
    for part in source:
        s = part["start"]
        lo,hi = max(start,s),min(end,s+part["qlen"])
        if lo >= hi:
            continue
        require(cursor==lo, "gap or overlap in absolute gate rows")
        a,b = slice(lo-start,hi-start),slice(lo-s,hi-s)
        for k,x in out.items():
            y = part[k][b]
            require(y.dtype==x.dtype and y.shape==x[a].shape and y.device==x.device,
                    "gate slice ABI")
            x[a].copy_(y)
        runs.append((part,a,b,hi-lo))
        cursor = hi
    require(cursor==end, "incomplete gate rows")
    for part,a,b,n in runs:
        for k,x in out.items():
            require(np.array_equal(r.words(t,x[a],n,12),r.words(t,part[k][b],n,12)),
                    "gate copy drift")
    return out


def trajectory(t,r,models,data,arm):
    """No state is loaded from a native result or another crossed trajectory."""
    import numpy as np
    _,_,meta_builder,gdn,_,_ = models
    kernel = gdn._get_fla_gdn_prefill_op()
    require(kernel is not None, "missing native FLA")
    target = data[arm[1]]
    dev = target[0]["q"].device
    state = t.zeros((1,12,128,128),device=dev,dtype=t.float32)
    last = None
    for j,b in enumerate(target):
        n = b["qlen"]
        gate = recut(t,r,data[arm[0]],b)
        meta = meta_builder(None,t.tensor([0,n],device="cpu",dtype=t.int64),dev,
                            build_device_metadata=False)
        initial = state_words(t,r,state)
        require(not initial.any() if j==0 else np.array_equal(initial,last), "state carry")
        out,tail = gdn.DeviceOperator.fla_gdn_prefill(
            q=b["q"][None],k=b["k"][None],v=b["v"][None],g=gate["g"][None],
            beta=gate["beta"][None],initial_state=state.clone(),scale=128**-0.5,
            prebuilt_meta=meta,fused_fwd=kernel)
        require(tuple(out.shape)==(1,n,12,128) and out.dtype==t.bfloat16 and
                out.device==tail.device==dev, "FLA result ABI")
        state = tail.clone()
        last = state_words(t,r,state)
        bits = r.words(t,out,n,1536)
        if arm[0]==arm[1]:
            require(np.array_equal(bits,b["ref"]) and np.array_equal(last,b["last"]) and
                    (j==0 or np.array_equal(initial,target[j-1]["last"])),
                    "diagonal control drift "+arm+" block "+str(j))
        yield dict(start=b["start"],end=b["start"]+n,bits=bits,initial=initial,last=last)


def compare(paths,length):
    """Walk the union of cuts without actually cutting any FLA call there."""
    import numpy as np
    require(set(paths)==set(ARMS) and length>0, "four trajectories required")
    pairs = {(a,b):dict(rows=0,words=0,first=None,states=[]) for a,b in combinations(ARMS,2)}
    now = {}
    counts = dict.fromkeys(ARMS,0)
    pos = 0
    while pos<length:
        for arm in ARMS:
            if arm not in now or now[arm]["end"]==pos:
                v = next(paths[arm],None)
                require(v is not None and v["start"]==pos and pos<v["end"]<=length and
                        v["bits"].shape==(v["end"]-pos,1536), "trajectory coverage")
                now[arm] = v
                counts[arm] += 1
        require(now["AA"]["end"]==now["RA"]["end"] and now["AR"]["end"]==now["RR"]["end"],
                "changed FLA boundaries")
        end = min(v["end"] for v in now.values())
        for (a,b),m in pairs.items():
            x,y = now[a],now[b]
            for i in range(pos,end,512):
                n = min(end-i,512)
                ix,iy = i-x["start"],i-y["start"]
                diff = x["bits"][ix:ix+n]!=y["bits"][iy:iy+n]
                rows = np.flatnonzero(diff.any(axis=1))
                m["rows"] += len(rows)
                m["words"] += int(np.count_nonzero(diff))
                if len(rows) and m["first"] is None:
                    m["first"] = i+int(rows[0])
            if pos==0:
                m["states"].append([0,int(np.count_nonzero(x["initial"]!=y["initial"]))])
            if x["end"]==y["end"]==end:
                m["states"].append([end,int(np.count_nonzero(x["last"]!=y["last"]))])
        pos = end
    require(all(next(p,None) is None for p in paths.values()),"unexpected extra block")
    return dict(blocks=counts,pairs={a+"_"+b:v for (a,b),v in pairs.items()})


def run(t,r,models,ids,blocks,anchors,prior):
    data,native = capture(t,r,models,ids,blocks,anchors,prior)
    paths = {arm:trajectory(t,r,models,data,arm) for arm in ARMS}
    result = compare(paths,len(ids))
    diag = result["pairs"]["AA_RR"]
    require(all(diag[k]==native["delta"]["fla"][k] for k in ("rows","first")) and
            (diag["states"][-1][1]==0)==native["final_fla_equal"], "diagonal comparison")
    return dict(result,native=native,diagonal_bitwise_controls=True,
                controls="AA/RR every FLA row, every FP32 input and output state",
                state_index="[absolute end exclusive, unequal FP32 words], shared cuts only")


def main():
    require(len(sys.argv)==3 and sys.argv[2] in ("plan","run"),"usage: cross40.py D plan|run")
    d = Path(sys.argv[1]).resolve(strict=True)
    r,pins,ids,blocks,anchors,prior = prepare(d)
    report = dict(source=sha256(Path(__file__).read_bytes()).hexdigest(),native_receipt=NATIVE,
                  key="request-23",prompt=LENGTH,layer=0,rank=0,physical=2,owners=dict(zip("AR",base.OWNERS)),
                  starts=prior["starts"],arms=list(ARMS),order="native gates / native FLA cuts",
                  live_anchor_pairs=dict(A=0,R=12),unobserved_height_assumes_no_padding=True,
                  formal=False,TP4=False,full_state=False,no_collectives=True,
                  performance_claim=False,numerical_approval=False,plan_only=sys.argv[2]=="plan")
    if not report["plan_only"]:
        require(os.environ.get("ASCEND_RT_VISIBLE_DEVICES")=="0","logical device restriction")
        import torch as t
        import torch_npu
        import tw_capture
        from vllm_ascend.utils import bootstrap_custom_op_env,enable_custom_op
        bootstrap_custom_op_env()
        t.set_num_threads(1)
        t.npu.set_device(0)
        require(tw_capture.physical(0)==2 and t.npu.device_count()==1,"physical mapping")
        enable_custom_op()
        stack = [version(k) for k in ("vllm","vllm-ascend")]
        require(stack==prior["stack"] and torch_npu.__version__==prior["torch_npu"],"stack")
        with t.inference_mode():
            report.update(run(t,r,r.setup(t,0,pins),ids,blocks,anchors,prior))
        report.update(stack=stack,torch_npu=torch_npu.__version__)
    print(json.dumps(report,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
