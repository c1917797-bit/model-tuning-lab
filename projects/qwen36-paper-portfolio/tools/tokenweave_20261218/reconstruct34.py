"""Private TP4 layer-zero reconstruction of an uncached Q64 first prefill block.

The caller supplies the true first-block offset and total worker row count.
Zeros stand in for unrelated rows. No token, cache or reference feedback.
Reconstruction requires an independent match to all four historical input and
local projection digests before its outputs can be used as evidence.
"""
from hashlib import sha256
import json
from pathlib import Path
from types import FunctionType

import conv24
import embed24 as emb
from embed24 import check

SOURCES = {"embed24.py": "c01846ec5ede977e71b98e2070a039be397fb7886088befa4e1a1f065a2dc316",
           "conv24.py": "75a3dd6231f169c58f94714170e600616c41876942c4a8da27fdd8dc811bd7a2"}
SPEC = {
    "norm": ("norm.weight", (128,), "BF16",
             "70d11f294923a94aac97bedd27e596dbf496746c6b9e3b2b7c38798a0d2522cc"),
    "out": ("out_proj.weight", (5120,6144), "BF16",
            "87b442961543b1d794219563100c9728529f75bc513f01cbbbaeab6ca89b33fe"),
}


def _output():
    # Reuse the pinned BF16 reader with a private tensor inventory.
    read = conv24._read
    return FunctionType(read.__code__,dict(read.__globals__,SPEC=SPEC))(emb.MODEL)


def _weight_pins(info,rank):
    result = {}
    for name,pieces in emb._rank_runs(rank).items():
        h = sha256()
        for key,start,count in pieces:
            d = info[key]
            with d.path.open("rb") as f:
                f.seek(d.offset+start*emb.HIDDEN*2)
                n = count*emb.HIDDEN*2
                while n:
                    block = f.read(min(n,1024*1024))
                    check(block, "truncated "+key)
                    h.update(block)
                    n -= len(block)
            check(emb._stat(d.path)==d.identity,"rank shard changed")
        result[name] = h.hexdigest()
    return result


def _sources():
    result = {}
    for mod in (conv24,emb):
        name = mod.__name__+".py"
        path = Path(mod.__file__).resolve()
        check(path.name==name and path.parent==Path(__file__).resolve().parent,"import location")
        result[name] = sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    check(result==SOURCES,"dependency changed")
    return result


def _base():
    check(emb.MODEL==conv24.MODEL and emb.INDEX==conv24.INDEX,"model drift")
    return dict(model=str(emb.MODEL),index_sha256=emb.INDEX,layer=0,tp=4,
                sources=_sources(),conv=conv24.manifest(),
                output={k:dict(name=conv24.PREFIX+name,shape=list(shape),dtype=dtype,sha256=pin)
                        for k,(name,shape,dtype,pin) in SPEC.items()})


def manifest():
    """CPU only, no torch import, model server or collective."""
    result = _base()
    _output()  # Verify the full BF16 weights at planning time.
    info = emb._ranges(emb.MODEL)
    return dict(result,weights=[_weight_pins(info,r) for r in range(4)])


def _shard(t,raw,rank):
    check(type(rank) is int and 0<=rank<4,"TP rank")
    def tensor(key):
        return t.frombuffer(bytearray(raw[key]),dtype=t.bfloat16).reshape(SPEC[key][1])
    # RowParallelLinear splits the input width, not the output dimension.
    return tensor("norm"),tensor("out").chunk(4,dim=1)[rank].contiguous()


def _block(t,m,weights,meta_builder,gdn,gate,wo,prompt,offset,total,n):
    check(all(type(x) is int for x in (offset,total,n)) and offset>=0 and 3<=n<=len(prompt)
          and offset+n<=total<=emb.MAX_ROWS,"first-block extent")
    with t.inference_mode():
        x = m.project(prompt[:n],offset=offset,total=total)
        qkv = x["qkv"].contiguous()
        conv = conv24.replay(qkv,x["b"].contiguous(),x["a"].contiguous(),None,weights)
        meta = meta_builder(None,t.tensor([0,n],device="cpu",dtype=t.int64),qkv.device,
                            build_device_metadata=False)
        # Fresh state on each invocation, even when reusing one worker.
        initial = t.zeros((1,12,128,128),device=qkv.device,dtype=t.float32)
        kernel = gdn._get_fla_gdn_prefill_op()
        check(kernel is not None,"native FLA unavailable")
        out,_ = gdn.DeviceOperator.fla_gdn_prefill(
            q=conv["q"],k=conv["k"],v=conv["v"],g=conv["g"],beta=conv["beta"],
            initial_state=initial,scale=128**-0.5,prebuilt_meta=meta,fused_fwd=kernel)
        check(tuple(out.shape)==(1,n,12,128) and out.dtype==t.bfloat16,
              "native prefill output")
        target = slice(offset,offset+n)
        core = out.new_zeros((total,12,128))
        z = out.new_zeros((total,12,128))
        core[target].copy_(out[0])
        z[target].copy_(x["z"].reshape(n,12,128))
        act = gate(core.reshape(-1,128),z.reshape(-1,128)).reshape(total,1536)
        local = m.gemm(act,wo,None)
        for v,width in ((act,1536),(local,5120)):
            check(tuple(v.shape)==(total,width) and v.dtype==t.bfloat16 and
                  v.device==qkv.device and v.is_contiguous(),"out projection ABI")
        a,b = act[target].clone(),local[target].clone()
        check(bool((t.isfinite(a).all() & t.isfinite(b).all()).item()),"nonfinite block")
        return a,b


def _gate(t,norm):
    from vllm_ascend.ops.layernorm import LayerNormFn
    check(tuple(norm.shape)==(128,) and norm.dtype==t.bfloat16,"GDN norm weight")
    def gate(core,z):
        return LayerNormFn.apply(core,norm,None,z,1e-6,None,True,True)
    return gate


def setup(t,rank,pins):
    """Call after NPU selection and enable_custom_op. No collective or storage writes."""
    check(type(rank) is int and 0<=rank<4 and t.npu.current_device()==rank,"rank mapping")
    keys = _base()
    check(set(pins)==set(keys)|{"weights"} and all(pins[k]==v for k,v in keys.items())
          and len(pins["weights"])==4,"stale model plan")
    from vllm_ascend.ops import gdn
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
    from vllm_ascend.ops.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
    init_device_properties_triton()
    check(gdn is conv24._native(),"native GDN binding")
    device = "npu:"+str(rank)
    with t.inference_mode():
        m = emb.load_rank(rank,device,gemm="linear",pins=pins["weights"][rank])
        weights = conv24.load(rank,device)
        norm,host = _shard(t,_output(),rank)
        wo = emb._device_weight(t,host,device,2)
        gate = _gate(t,norm.to(device))

    def worker(prompt,offset,total,n):
        return _block(t,m,weights,_build_non_spec_chunked_prefill_metadata,gdn,
                      gate,wo,prompt,offset,total,n)
    return worker
