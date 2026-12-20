"""Layer-zero TP4 native GDN prefill reconstruction for state24 diagnostics.

manifest() is CPU-only. load(rank, device) and replay(qkv, b, a, previous,
weights) run under an already admitted worker. A call represents one logical
prefill segment. Only private scratch may be mutated by the stock operators.
No service, device selection, remote I/O, cache writes or tensor exports.
"""
from functools import lru_cache
from hashlib import sha256
import inspect
import json
from math import prod
from pathlib import Path
from typing import NamedTuple

MODEL = Path("/home/chicaihong/ascend/qwen38-runtime.gnYVlVHs/model")
INDEX = "77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df"
PREFIX = "model.language_model.layers.0.linear_attn."
CHANNELS = (512,512,1536)
SPEC = {
    "conv":("conv1d.weight",(10240,1,4),"BF16",
            "803a2591c4f5e7b1c2a7bdbbad78bbd0b68acdd0deab9552933ee7c337489dad"),
    "dt_bias":("dt_bias",(48,),"BF16",
               "969ce6b2149d20f0c365373fd89613167e373905c15f0e1cf5af62adf52228de"),
    "A_log":("A_log",(48,),"BF16",
             "429d53cd15ec0ea1a2d638100c3bbdf8d53505e69110fb17ee09d055c1fdbd34"),
}
SOURCES = {
    "gdn.py":"5e3b0fb0d9fd71bdcf64fdd5f0e182f12041e291b0122b638613ada2f53224ed",
    "device_op.py":"f4392f346816c85f138d7e033a924c6b628ae684cd4fcd7a6d8818518351b5c9",
    "triton/fused_gdn_gating.py":"5587bf3440e64eda125899f5de2d1ab609061e2b5336f847af101ada51d81058",
}


def check(ok,reason):
    if not ok:
        raise ValueError("conv24 "+reason)


def digest(raw):
    return sha256(raw).hexdigest()


def _read(model):
    model = Path(model)
    index = model/"model.safetensors.index.json"
    check(model.is_dir() and not model.is_symlink() and index.is_file()
          and not index.is_symlink(),"index path")
    data = index.read_bytes()
    check(digest(data)==INDEX,"index digest")
    files = json.loads(data)["weight_map"]
    result = {}
    for role,(name,shape,dtype,pin) in SPEC.items():
        key = PREFIX+name
        shard = files[key]
        path = model/shard
        check(Path(shard).name==shard and shard.endswith(".safetensors")
              and path.is_file() and not path.is_symlink(),"shard path")
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8),"little")
            check(0<size<=100_000_000,"header extent")
            desc = json.loads(f.read(size))[key]
            start,end = desc["data_offsets"]
            nbytes = prod(shape)*{"BF16":2,"F32":4}[dtype]
            check(desc["shape"]==list(shape) and desc["dtype"]==dtype and
                  0<=start<end and end-start==nbytes,"weight geometry "+role)
            f.seek(8+size+start)
            raw = f.read(nbytes)
            check(digest(raw)==pin,"weight digest "+role)
        result[role] = raw
    return result


def _rank(weights,rank):
    check(type(rank) is int and 0<=rank<4,"TP rank")
    local = {}
    for key,raw in weights.items():
        rows = SPEC[key][1][0]
        stride = len(raw)//rows
        widths = CHANNELS if key=="conv" else (12,)
        check(sum(widths)*4==rows and len(raw)==stride*rows,"shard geometry")
        # Mamba's column-parallel convolution shards Q/K/V separately.
        parts = []
        offset = 0
        for width in widths:
            a = offset+rank*width*stride
            parts.append(raw[a:a+width*stride])
            offset += 4*width*stride
        local[key] = b"".join(parts)
    return local


def manifest(model=MODEL):
    weights = _read(model)
    return dict(model=str(model),layer=0,tp=4,index_sha256=INDEX,
                tensors={k:dict(name=PREFIX+name,shape=list(shape),dtype=dtype,sha256=pin)
                         for k,(name,shape,dtype,pin) in SPEC.items()},
                rank_raw_sha256=[{k:digest(x) for k,x in _rank(weights,r).items()} for r in range(4)],
                native_sources=dict(SOURCES))


class Weights(NamedTuple):
    rank:int
    conv:object
    dt_bias:object
    A_log:object


def load(rank,device,model=MODEL):
    import torch
    raw = _rank(_read(model),rank)
    def tensor(key,dtype):
        stored = {"BF16":torch.bfloat16,"F32":torch.float32}[SPEC[key][2]]
        x = torch.frombuffer(bytearray(raw[key]),dtype=stored)
        return x.to(device=device,dtype=dtype)
    kernel = tensor("conv",torch.bfloat16).view(2560,4).transpose(0,1).contiguous()
    return Weights(rank,kernel,
                   tensor("dt_bias",torch.bfloat16),tensor("A_log",torch.float32))


@lru_cache(maxsize=1)
def _native():
    from vllm_ascend.device import device_op
    from vllm_ascend.ops import gdn
    check(gdn.DeviceOperator is device_op.BaseDeviceAdaptor,"unexpected device adaptor")
    paths = {"gdn.py":Path(gdn.__file__),"device_op.py":Path(device_op.__file__)}
    for role,pin in SOURCES.items():
        path = paths.get(role,paths["gdn.py"].parent/role)
        check(digest(path.read_bytes())==pin,"native source "+role)
    return gdn


def native_identity():
    """Call after image startup. Record the actual FLA binding without assuming a pin."""
    op = inspect.unwrap(_native().causal_conv1d_fn)
    module = inspect.getmodule(op)
    name = getattr(module,"__name__",None) or getattr(op,"__module__",None)
    path = getattr(module,"__file__",None)
    actual = None
    if path and Path(path).is_file():
        h = sha256()
        with Path(path).open("rb") as f:
            for block in iter(lambda:f.read(1024*1024),b""):
                h.update(block)
        actual = h.hexdigest()
    return dict(pinned=dict(SOURCES),causal_module=name,causal_file=str(path) if path else None,
                causal_sha256=actual,causal_pinned=False)


def replay(qkv,b,a,previous,weights):
    """Reconstruct one segment's unnormalized FLA inputs. Preserve the batch axis."""
    import torch
    n = len(qkv)
    check(type(weights.rank) is int and 0<=weights.rank<4 and 3<=n<=8064,"rank or prefill extent")
    def abi(x,shape,name,dtype=torch.bfloat16,contiguous=True):
        check(tuple(x.shape)==shape and x.dtype==dtype and x.device==qkv.device and
              (not contiguous or x.is_contiguous()),"tensor "+name)
    abi(qkv,(n,2560),"qkv")
    abi(b,(n,12),"b")
    abi(a,(n,12),"a")
    if previous is not None:
        abi(previous,(3,2560),"previous")
    abi(weights.conv,(4,2560),"conv")
    abi(weights.A_log,(12,),"A_log",torch.float32)
    abi(weights.dt_bias,(12,),"dt_bias")
    with torch.inference_mode():
        return _segment(_native(),qkv,b,a,previous,weights,abi)


def _segment(gdn,qkv,b,a,previous,weights,abi):
    import torch
    n = len(qkv)
    states = qkv.new_zeros((2,4,2560))
    if previous is not None:
        states[1,:3].copy_(previous)
    # One private MTP1 slot. Slot zero is reserved for padding. Keep the
    # input separate from the stock convolution's potentially writable x.
    output = gdn.causal_conv1d_fn(
        qkv.clone(),weights.conv,None,conv_states=states,
        query_start_loc=torch.tensor([0,n],device=qkv.device,dtype=torch.int32),
        cache_indices=gdn._normalize_causal_cache_indices(
            torch.tensor([1],device=qkv.device,dtype=torch.int32)),
        has_initial_state=torch.tensor([previous is not None],device=qkv.device,dtype=torch.bool),
        activation="silu",pad_slot_id=gdn.PAD_SLOT_ID,null_block_id=0,head_num=20)
    q,k,v = gdn._split_head_first_conv_output(output,4,12)
    g,beta = gdn.DeviceOperator.fused_gdn_gating(weights.A_log,a,b,weights.dt_bias)
    for key,x,heads in (("q",q,4),("k",k,4),("v",v,12)):
        abi(x,(1,n,heads,128),key,contiguous=False)
    abi(g,(1,n,12),"g",torch.float32,False)
    abi(beta,(1,n,12),"beta",contiguous=False)
    return dict(q=q,k=k,v=v,g=g,beta=beta,conv_out_state=states[1,:3].clone())
