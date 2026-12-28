"""Qwen3.8-27B TP4 load-time layout diagnostic. No hooks installed on import.

Use wrap_load_model(native, on_packed) on a fresh worker. The caller persists
the JSON receipt via on_packed before control returns to the drafter. Abort
the worker on any error, including persistence failure. Never retry partway.
Only the four matrices of each of the 63 real projection edges are packed.
"""
from dis import get_instructions
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from types import FunctionType

ND, NZ = 2, 29
COUNT = 63
INDEX = "77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df"
SHAPES = {"o": (5120, 1536), "g": (8704, 5120), "d": (5120, 4352),
          "q": (3584, 5120), "qz": (4096, 5120), "ba": (24, 5120)}


def check(ok, label):
    if not ok:
        raise RuntimeError("chain33 NZ: " + label)


def _span(x):
    store = x.untyped_storage()
    start = store.data_ptr()
    size = store.nbytes()
    check(start > 0 or size == 0, "missing storage")
    return start, start + size


def _overlap(a, b):
    return max(a[0], b[0]) < min(a[1], b[1])


def _matrix(x, t, npu, shape, device, fmt):
    check(x.dtype == t.bfloat16 and tuple(x.shape) == shape and x.device == device
          and x.is_contiguous() and x.storage_offset() == 0
          and int(npu.get_npu_format(x)) == fmt, "invalid matrix or format")
    begin, end = _span(x)
    check(x.data_ptr() == begin and end-begin == x.numel()*2, "partial storage")
    return begin, end


def _loose_tensors(owner, t):
    """Also catch tensor views kept outside the registered module state."""
    seen = set()
    def visit(value):
        if isinstance(value, t.Tensor):
            yield value
        elif id(value) not in seen and isinstance(value, (dict, list, tuple)):
            seen.add(id(value))
            for item in value.values() if isinstance(value, dict) else value:
                yield from visit(item)
    for key, value in vars(owner).items():
        if key not in ("_parameters", "_buffers", "_modules"):
            yield from visit(value)


def _inventory(model, t, device, names):
    # remove_duplicate=False is essential for aliases in sibling/MTP modules.
    entries = {}
    spans = {}
    for kind, members in (("p",model.named_parameters), ("b",model.named_buffers)):
        for name, value in members(remove_duplicate=False):
            key = kind, name
            check(key not in entries, "duplicate registration")
            span = _span(value) if value.device == device else None
            if span:
                spans[key] = span
            entries[key] = (id(value), span, value.device, value.dtype,
                            tuple(value.shape), tuple(value.stride()), value.storage_offset())
    for module in model.modules():
        for i, value in enumerate(_loose_tensors(module,t)):
            if value.device == device:
                spans[("extra",id(module),i)] = _span(value)
    for name in names:
        key = "p", name
        check(key in spans and entries[key][0] == id(model.get_parameter(name)),
              "unexpected registered weight " + name)
        check(all(k == key or not _overlap(spans[key], s) for k,s in spans.items()),
              "aliased weight " + name)
    return entries, spans


def _scope(prefix):
    check(prefix in ("", "language_model."), "unknown layer root")
    active, protected = [], []
    for i in range(COUNT+1):
        layer = f"{prefix}model.layers.{i}."
        full = i % 4 == 3
        out = "self_attn.o_proj" if full else "linear_attn.out_proj"
        qkv = "self_attn.qkv_proj" if full else "linear_attn.in_proj_qkvz"
        q = (i-1, "q" if full else "qz", layer + qkv + ".weight")
        (active if i else protected).append(q)
        current = active if i < COUNT else protected
        for role, suffix in (("o", out), ("g", "mlp.gate_up_proj"), ("d", "mlp.down_proj")):
            current.append((i, role, layer + suffix + ".weight"))
        if not full:
            protected.append((i, "ba", layer+"linear_attn.in_proj_ba.weight"))
    check(len(active)==252 and len(protected)==52 and
          len({n for _,_,n in active+protected})==304, "projection scope")
    selected = [x for x in active if x[1] in ("o","g","qz")]
    protected += [x for x in active if x[1] in ("q","d")]
    check(len(selected)==173 and len(protected)==131, "selective scope")
    return selected, protected


def _targets(model,t,npu,device,shapes,after):
    prefix = "language_model." if hasattr(model, "language_model") else ""
    layers = getattr(model, "language_model", model).model.layers
    check(len(layers)==64 and model.get_submodule(prefix+"model.layers") is layers,
          "expected 64 layers")
    active, protected = _scope(prefix)
    guards = []
    for j, (_, role, name) in enumerate(active + protected):
        mod = model.get_submodule(name.rsplit(".",1)[0])
        p = mod.weight
        check(mod._parameters.get("weight") is p and model.get_parameter(name) is p
              and isinstance(p, t.nn.Parameter) and not p.requires_grad and p.grad is None,
              "parameter identity " + name)
        if j < len(active):
            _matrix(p,t,npu,shapes[role],device,NZ if after else ND)
        else:
            check(tuple(p.shape)==shapes[role] and p.device==device and p.dtype==t.bfloat16,
                  "protected weight " + name)
            guards.append([name,int(npu.get_npu_format(p))])
    return prefix, active, guards


def _convert(p, t, npu, shape, device, occupied, sample):
    # Keep one old ND matrix alive only through this layer's exact check.
    from torch.multiprocessing.reductions import StorageWeakRef
    src = p.detach()
    source_ref = StorageWeakRef(src.untyped_storage())
    old = _matrix(src,t,npu,shape,device,ND)
    packed = npu.npu_format_cast(src,NZ)
    fresh = _matrix(packed,t,npu,shape,device,NZ)
    check(all(not _overlap(fresh,s) for s in occupied.values()), "packed storage alias")
    back = npu.npu_format_cast(packed,ND)
    restored = _matrix(back,t,npu,shape,device,ND)
    back_ref = StorageWeakRef(back.untyped_storage())
    sample()
    check(not _overlap(restored,fresh) and
          all(not _overlap(restored,s) for s in occupied.values()), "round-trip alias")
    check(_matrix(src,t,npu,shape,device,ND) == old and
          t.equal(src.view(t.int16), back.view(t.int16)), "BF16 round-trip drift")
    del back
    # Preserve the vLLM Parameter subclass, loader attributes and object identity.
    p.data = packed
    check(_matrix(p,t,npu,shape,device,NZ) == fresh, "format not installed")
    return fresh, source_ref, back_ref


def _digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _summary(prefix,shapes):
    active,_ = _scope(prefix)
    sizes = [shapes[role][0]*shapes[role][1]*2 for _,role,_ in active]
    return dict(schema="q38-layout-33-v1",prefix=prefix,model_layers=64,layers=COUNT,
                weights=len(active),last_layer=63,source_format=ND,destination_format=NZ,
                names=[n for _,_,n in active],dtype="bfloat16",shapes={k:list(v) for k,v in shapes.items()},
                role_counts={role:sum(r==role for _,r,_ in active) for role in ("o","g","d","q","qz")},
                logical_weight_bytes=sum(sizes),max_two_temporaries_bytes=2*max(sizes))


def _pack(model,t,npu,device,shapes,meter):
    check(isinstance(model,t.nn.Module), "main module")
    with t.no_grad():
        prefix, active, guards = _targets(model,t,npu,device,shapes,False)
        data = _summary(prefix,shapes)
        before, spans = _inventory(model,t,device,data["names"])
        start = meter.memory_allocated()
        previous = meter.max_memory_allocated()
        high = start
        def sample():
            nonlocal high
            high = max(high,meter.memory_allocated())
        changed = set()
        proof = []
        for edge,role,name in active:
            key = "p",name
            p = model.get_parameter(name)
            check(id(p)==before[key][0] and _span(p)==spans[key], "input changed "+name)
            fresh, source, back = _convert(p,t,npu,shapes[role],device,spans,sample)
            # A weak reference to the *storage*, not just its Python tensor,
            # also catches unregistered views outside the model. Never hold an
            # old tensor while packing the next weight. Allow pending copies
            # to finish before refusing the process.
            if not (source.expired() and back.expired()):
                meter.synchronize()
            check(source.expired() and back.expired(), "retained ND storage "+name)
            spans[key] = fresh
            changed.add(key)
            proof.append([edge,role,name,fresh[1]-fresh[0],True,True,True])
        check(_targets(model,t,npu,device,shapes,True)==(prefix,active,guards), "post-load paths")
        after, final = _inventory(model,t,device,data["names"])
        check(set(before)==set(after) and spans==final and len(changed)==len(active),
              "module or storage drift")
        for key, old in before.items():
            current = after[key]
            if key in changed:
                check(old[0]==current[0] and old[1]!=current[1] and old[2:]==current[2:],
                      "parameter replacement")
            else:
                check(old==current, "unrelated parameter or buffer changed")
        meter.synchronize()
        end = meter.memory_allocated()
        peak = meter.max_memory_allocated()
    data.update(untouched_registered_tensors=len(before)-len(changed),exact_roundtrips=len(proof),
                source_storages_released=len(proof),restored_storages_released=len(proof),
                protected_formats=guards,checked_aliases=True,registered_tensors=len(before),
                proof_columns=["edge","role","name","bytes","exact","source_expired","back_expired"],
                proof=proof,proof_sha256=_digest(proof),
                memory=dict(allocated_before=start,allocated_after=end,peak_before=previous,
                            peak_after=peak,sampled_peak=high,allocated_delta=end-start))
    return data


def verify_receipt(data):
    """CPU-safe receipt recheck. The owner separately verifies PID, source, rank
    mapping, file identity, and four distinct workers. No allocator reset.
    """
    prefix = data["prefix"]
    target = _summary(prefix,SHAPES)
    check(all(data[k]==v for k,v in target.items()), "scope drift")
    active,protected = _scope(prefix)
    check(data["index_sha256"]==INDEX and data["versions"]==["0.30.0","0.30.0"]
          and data["tp"]==4 and type(data["rank"]) is int and data["rank"] in range(4),
          "runtime identity")
    check(data["exact_roundtrips"]==data["source_storages_released"]==
          data["restored_storages_released"]==len(active) and data["checked_aliases"] is True
          and data["registered_tensors"]==data["untouched_registered_tensors"]+len(active)
          and data["untouched_registered_tensors"]>=len(protected), "coverage")
    check(data["proof_columns"]==["edge","role","name","bytes","exact","source_expired","back_expired"],
          "proof columns")
    expected = [[i,k,n,2*SHAPES[k][0]*SHAPES[k][1],True,True,True] for i,k,n in active]
    check(data["proof_sha256"]==_digest(data["proof"])==_digest(expected), "conversion proof")
    guarded = data["protected_formats"]
    check([n for n,_ in guarded]==[n for _,_,n in protected] and
          all(type(v) is int for _,v in guarded), "protected projections")
    memory = data["memory"]
    start,end,prev,peak,high,delta = [memory[k] for k in (
        "allocated_before","allocated_after","peak_before","peak_after","sampled_peak","allocated_delta")]
    check(all(type(x) is int for x in (start,end,prev,peak,high,delta)) and
          0<start<=prev<=peak and start<=high<=peak and 0<end<=peak and delta==end-start,
          "allocator evidence")
    return True


def pack(model, *, model_dir=None):
    """Run after loading a fresh Qwen3.8-27B main module, before graph capture."""
    import torch
    import torch_npu
    from vllm.distributed import get_tp_group
    versions = [version(k).split("+")[0] for k in ("vllm","vllm-ascend")]
    check(versions==["0.30.0","0.30.0"], "expected 0.30.0")
    group = get_tp_group()
    from .device import binding
    rank, logical, actual = binding(torch, group)
    check(not torch.npu.is_current_stream_capturing(), "expected TP4 before graph capture")
    if model_dir is None:
        model_dir = getattr(getattr(model,"config",None),"_name_or_path",None)
    check(model_dir and Path(model_dir).is_dir(), "model directory unavailable")
    index = Path(model_dir)/"model.safetensors.index.json"
    pin = sha256(index.read_bytes()).hexdigest()
    check(pin==INDEX, "unrecognized model index")
    torch.npu.synchronize()
    receipt = _pack(model,torch,torch_npu,torch.device("npu",logical),SHAPES,torch.npu)
    receipt.update(rank=rank,logical=logical,physical=actual,tp=group.world_size,versions=versions,index_sha256=pin)
    verify_receipt(receipt)
    return receipt


def wrap_load_model(native,on_packed):
    """Return a loader, never assign it to the framework or mutate its globals."""
    check(isinstance(native,FunctionType) and callable(on_packed) and
          sum(i.opname=="LOAD_GLOBAL" and i.argval=="get_model"
              for i in get_instructions(native))==1, "unsupported loader")
    original = native.__globals__["get_model"]
    check(callable(original), "missing factory")

    @wraps(native)
    def call(self,*args,**kwargs):
        calls = 0
        complete = False
        def factory(*a,**kw):
            nonlocal calls,complete
            calls += 1
            check(calls==1 and not a and set(kw)=={"vllm_config"} and
                  kw["vllm_config"] is self.vllm_config, "unexpected model factory call")
            main = original(**kw)
            on_packed(pack(main,model_dir=self.vllm_config.model_config.model))
            complete = True
            return main
        check(native.__globals__["get_model"] is original,"factory changed")
        loader = FunctionType(native.__code__,dict(native.__globals__,get_model=factory),
                              native.__name__,native.__defaults__,native.__closure__)
        loader.__kwdefaults__ = native.__kwdefaults__
        result = loader(self,*args,**kwargs)
        check(calls==1 and complete, "skipped packing")
        return result
    return call
