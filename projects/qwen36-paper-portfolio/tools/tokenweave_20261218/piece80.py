"""S80. Reuse an unchanged native FLA call across different real layers.

This is an isolated graph replay. Excludes projections, surrounding state
gather/scatter, TP communications and the service. Refuse changes to kernel
metadata, layout or input arity within a graph. Never load a target as input.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite,prod
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

INPUT=("q","k","v","g","beta","initial_state")
OUTPUT=("out","last")
PLAN=dict(blocks=12,order="AB BA BA AB",frames_per_block=4,warm_blocks=2)
PINS={"ops/gdn.py":"5e3b0fb0d9fd71bdcf64fdd5f0e182f12041e291b0122b638613ada2f53224ed",
      "ops/gdn_attn_builder.py":"66c1475836292660b6502cfcfc08f8a0dcd3e25f4941dcec11d6db0baa96987a",
      "device/device_op.py":"f4392f346816c85f138d7e033a924c6b628ae684cd4fcd7a6d8818518351b5c9"}


def need(ok,key):
    if not ok:
        raise ValueError(key)


def read(path,pin=None):
    need(path==path.resolve(strict=True) and path.is_file(),"private file path")
    data=path.read_bytes()
    need(not pin or sha256(data).hexdigest()==pin,"bad digest "+path.name)
    return data


def order(i):
    return "AB" if i%4 in (0,3) else "BA"


def geometry(row):
    return (row["cu"],row["chunks"],row["keep"],row["scale"],
            [(row[k]["shape"],row[k]["stride"],row[k]["dtype"]) for k in INPUT+OUTPUT])


def verify_set(items):
    need(len(items)==4 and all(geometry(x)==geometry(items[0]) for x in items),
         "changed FLA descriptor across layers")
    for x in items:
        cu=x["cu"]
        need(x["keep"] is None and cu[0]==0 and all(a<b for a,b in zip(cu,cu[1:]))
             and cu[-1]==x["q"]["shape"][1] and cu[-1]<=8064 and
             x["scale"]==128**(-0.5),"unknown sequence metadata")
    need(len({x["q"]["sha256"] for x in items})==4 and
         len({x["out"]["sha256"] for x in items})==4,"stale layer reuse")


def dataset(folder,pin,rank):
    raw=read(folder/"events.jsonl",pin)
    rows=[json.loads(line) for line in raw.splitlines()]
    result=[]
    for row in rows:
        if not row["saved"]:
            continue
        need(row["rank"]==rank and row["group"] in ("tail","mixed") and
             len(row["queries"])==len(row["us"])==48 and len(row["saved"])==4,
             "coverage")
        paths=[]
        for i,sample in enumerate(row["saved"]):
            name="s%d-f%d"%(row["step"],i)
            need(sample["name"]==name,"sample index")
            item=json.loads(read(folder/name/"meta.json",sample["sha256"]))
            for k in INPUT+OUTPUT:
                x=item[k]
                width={"torch.float32":4,"torch.bfloat16":2}[x["dtype"]]
                need(0<prod(x["shape"])*width==x["bytes"]<=200000000 and
                     len(x["shape"])==len(x["stride"]),"tensor ABI")
            paths.append((folder/name,item))
        verify_set([x for _,x in paths])
        result.append((row,paths))
    need({x["group"] for x,_ in result}=={"tail","mixed"},"missing region")
    return result


def materialize(t,device,folder,info):
    def get(k):
        spec=info[k]
        blob=read(folder/(k+".bin"),spec["sha256"])
        need(len(blob)==spec["bytes"],"file length")
        kind={"torch.bfloat16":t.bfloat16,"torch.float32":t.float32}[spec["dtype"]]
        cpu=t.frombuffer(bytearray(blob),dtype=kind).reshape(spec["shape"])
        need(bool(t.isfinite(cpu).all()),"nonfinite input")
        y=t.empty_strided(cpu.shape,spec["stride"],dtype=kind,device=device)
        y.copy_(cpu)
        return y
    return tuple(get(k) for k in INPUT)


def compare(t,values,info):
    need(len(values)==2,"output count")
    result=[]
    for x,k in zip(values,OUTPUT):
        spec=info[k]
        need(list(x.shape)==spec["shape"] and str(x.dtype)==spec["dtype"],"return ABI")
        cpu=x.detach().cpu().contiguous()
        need(bool(t.isfinite(cpu).all()),"nonfinite output")
        digest=sha256(memoryview(cpu.view(t.uint8).numpy()).cast("B")).hexdigest()
        result.append(digest==spec["sha256"])
    return result


class Piece:
    """One exact metadata signature. No KV/SSM cache write or external state."""
    def __init__(self,t,kernel,example):
        self.inputs=tuple(t.empty_strided(x.shape,x.stride(),dtype=x.dtype,device=x.device)
                          for x in example)
        need(len(example)==len(INPUT) and all(a.stride()==b.stride()
             for a,b in zip(self.inputs,example)),"capture layout")
        for fixed,x in zip(self.inputs,example):
            fixed.copy_(x)
        self.graph=t.npu.NPUGraph()
        self.stream=t.npu.Stream()
        self.stream.wait_stream(t.npu.current_stream())
        with t.npu.graph(self.graph,stream=self.stream):
            self.outputs=kernel(*self.inputs)
        t.npu.current_stream().wait_stream(self.stream)

    def __call__(self,*args):
        need(len(args)==len(self.inputs),"replay input count")
        for target,x in zip(self.inputs,args):
            need(x.shape==target.shape and x.stride()==target.stride()
                 and x.dtype==target.dtype and x.device==target.device,"replay metadata")
            target.copy_(x)
        self.graph.replay()
        # Real callers keep both tensors until merging and writing the state.
        return tuple(x.clone() for x in self.outputs)


def summarize(blocks):
    need(len(blocks)==PLAN["blocks"],"repetition")
    by={"wall":[],"device":[]}
    count=0
    for i,block in enumerate(blocks):
        need("".join(v["mode"] for v in block)==order(i),"arm coverage")
        for arm in block:
            need(len(arm["exact"])==4 and all(len(v)==2 for v in arm["exact"]),"frame coverage")
            need(all(type(b) is bool for v in arm["exact"] for b in v),"verdict type")
            count+=sum(not b for v in arm["exact"] for b in v)
        for name,rows in by.items():
            d={v["mode"]:v[name+"_us"] for v in block}
            need(all(type(x) in (float,int) and isfinite(x) and x>0 for x in d.values()),"clock")
            rows.append((d["A"],d["B"]))
    answer={"unequal":count,"checks":len(blocks)*16}
    for clock,rows in by.items():
        delta=[a-b for a,b in rows]
        answer[clock]=dict(native_us=median(a for a,_ in rows),graph_us=median(b for _,b in rows),
                           saved_us=median(delta),wins=sum(d>0 for d in delta),
                           min_order_us=min(median(x for i,x in enumerate(delta) if order(i)==o)
                                            for o in ("AB","BA")))
    return answer


def bench(t,gdn,builder,device,row,paths):
    meta=paths[0][1]
    preb=builder(None,t.tensor(meta["cu"],dtype=t.int64,device="cpu"),
                 device,build_device_metadata=False)
    need(preb.keep_meta is None and list(preb.cu_seqlens_host)==meta["cu"]
         and list(preb.chunk_indices_chunk64_host)==meta["chunks"],"chunk layout")
    op=gdn._get_fla_gdn_prefill_op()
    need(op is not None,"native FLA not installed")
    def kernel(q,k,v,g,beta,h):
        return gdn.DeviceOperator.fla_gdn_prefill(q=q,k=k,v=v,g=g,beta=beta,
            initial_state=h,scale=meta["scale"],prebuilt_meta=preb,fused_fwd=op)
    data=[materialize(t,device,folder,info) for folder,info in paths]
    def checks(outputs):
        return [compare(t,y,info) for y,(_,info) in zip(outputs,paths,strict=True)]
    original=checks([kernel(*inputs) for inputs in data])
    need(all(all(x) for x in original),"native vs service")
    t.npu.synchronize()
    memory=t.npu.memory_allocated()
    start=perf_counter_ns()
    piece=Piece(t,kernel,data[0])
    t.npu.synchronize()
    setup=(perf_counter_ns()-start)/1000
    resident=t.npu.memory_allocated()-memory
    def trial(mode,i):
        f=kernel if mode=="A" else piece
        # Rotate the four distinct examples identically within each pair.
        j=i%4
        args=data[j:]+data[:j]
        a=t.npu.Event(enable_timing=True)
        b=t.npu.Event(enable_timing=True)
        t.npu.synchronize()
        before=perf_counter_ns()
        a.record()
        outputs=[f(*x) for x in args]
        b.record()
        b.synchronize()
        wall=(perf_counter_ns()-before)/4000
        device_us=a.elapsed_time(b)*250.
        return dict(mode=mode,wall_us=wall,device_us=device_us,
                    exact=checks(outputs[-j:]+outputs[:-j]))
    warm=[[trial(m,i) for m in order(i)] for i in range(PLAN["warm_blocks"])]
    blocks=[[trial(m,i) for m in order(i)] for i in range(PLAN["blocks"])]
    # Guard against mutating an input or a captured initial state.
    unchanged=all(compare_input(t,args,info) for args,(_,info) in zip(data,paths,strict=True))
    warm_ok=all(all(pair) for b in warm for r in b for pair in r["exact"])
    summary=summarize(blocks)
    return dict(step=row["step"],group=row["group"],occurrence=row["occurrence"],rows=meta["cu"][-1],
                frames=[p.name for p,_ in paths],native=original,capture_us=setup,
                extra_bytes=resident,blocks=blocks,warm_ok=warm_ok,unchanged=unchanged,
                summary=summary,exact=unchanged and warm_ok and not summary["unequal"])


def compare_input(t,args,meta):
    for k,x in zip(INPUT,args,strict=True):
        cpu=x.detach().cpu().contiguous()
        if sha256(memoryview(cpu.view(t.uint8).numpy()).cast("B")).hexdigest()!=meta[k]["sha256"]:
            return False
    return True


def run(folder,rank,pin):
    from tw_capture import physical
    frames=dataset(folder,pin,rank)
    import torch as t
    import torch_npu
    from vllm_ascend.utils import bootstrap_custom_op_env,enable_custom_op
    bootstrap_custom_op_env()
    t.set_num_threads(1)
    t.npu.set_device(0)
    need(t.npu.device_count()==1 and physical(0)==rank+2,"physical device")
    enable_custom_op()
    from vllm_ascend.ops import gdn
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
    from vllm_ascend.ops.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
    init_device_properties_triton()
    home=Path(gdn.__file__).resolve().parents[1]
    for name,val in PINS.items():
        read(home/name,val)
    with t.inference_mode():
        cases=[bench(t,gdn,_build_non_spec_chunked_prefill_metadata,t.device("npu:0"),row,x)
               for row,x in frames]
    return dict(cases=cases,rank=rank,physical=physical(0),events=pin,plan=PLAN,
                torch=str(t.__version__),torch_npu=str(torch_npu.__version__),
                exact=all(v["exact"] for v in cases),formal=False,numerical_gate_passed=False)


def main():
    parser=ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("rank",type=int,choices=range(4))
    parser.add_argument("pin")
    parser.add_argument("--inspect",action="store_true")
    x=parser.parse_args()
    if x.inspect:
        print([(a["step"],a["group"],b[0][1]["cu"][-1]) for a,b in dataset(x.folder,x.pin,x.rank)])
        return 0
    need(os.environ.get("ASCEND_RT_VISIBLE_DEVICES")==str(x.rank) and
         os.environ.get("QWEN_RUN_EVIDENCE"),"single owner")
    result=run(x.folder,x.rank,x.pin)
    print(json.dumps(result,allow_nan=False,sort_keys=True))
    return 0 if result["exact"] else 2


if __name__=="__main__":
    raise SystemExit(main())
