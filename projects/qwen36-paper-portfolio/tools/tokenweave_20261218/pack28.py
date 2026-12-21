"""Offline GateUp NZ deployment candidate. Importing never installs a hook.

pack(model) is a one-shot operation before the main model leaves get_model.
On ANY error discard the worker. A partial conversion must never be retried
or served. Only integer/string metadata is retained across conversions.
"""
from dis import get_instructions
from functools import wraps
from importlib.metadata import version
from types import FunctionType

ND, NZ = 2, 29
SHAPE = (8704, 5120)
COUNT = 63


def check(ok, label):
    if not ok:
        raise RuntimeError("GateUp NZ: " + label)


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


def _targets(model, t, npu, device, shape, after):
    prefix = "language_model." if hasattr(model, "language_model") else ""
    stem = prefix + "model.layers"
    trunk = getattr(model, "language_model", model)
    layers = trunk.model.layers
    check(len(layers) == COUNT+1 and model.get_submodule(stem) is layers, "expected 64 layers")
    keys = []
    for i, block in enumerate(layers):
        path = f"{stem}.{i}.mlp.gate_up_proj"
        name = path + ".weight"
        mod = block.mlp.gate_up_proj
        p = mod.weight
        check(model.get_submodule(path) is mod and mod._parameters.get("weight") is p
              and model.get_parameter(name) is p and isinstance(p, t.nn.Parameter)
              and not p.requires_grad and p.grad is None, "parameter identity " + name)
        _matrix(p, t, npu, shape, device, NZ if after and i<COUNT else ND)
        if i < COUNT:
            keys.append(name)
    return keys


def _convert(p, t, npu, shape, device, occupied):
    # Keep one old ND matrix alive only through this layer's exact check.
    src = p.detach()
    old = _matrix(src,t,npu,shape,device,ND)
    packed = npu.npu_format_cast(src,NZ)
    fresh = _matrix(packed,t,npu,shape,device,NZ)
    check(all(not _overlap(fresh,s) for s in occupied.values()), "packed storage alias")
    back = npu.npu_format_cast(packed,ND)
    restored = _matrix(back,t,npu,shape,device,ND)
    check(not _overlap(restored,fresh) and
          all(not _overlap(restored,s) for s in occupied.values()), "round-trip alias")
    check(_matrix(src,t,npu,shape,device,ND) == old and
          t.equal(src.view(t.int16), back.view(t.int16)), "BF16 round-trip drift")
    del back
    # Preserve the vLLM Parameter subclass, loader attributes and object identity.
    p.data = packed
    check(_matrix(p,t,npu,shape,device,NZ) == fresh, "format not installed")
    return fresh


def _pack(model,t,npu,device,shape):
    check(isinstance(model,t.nn.Module), "main module")
    with t.no_grad():
        names = _targets(model,t,npu,device,shape,False)
        before, spans = _inventory(model,t,device,names)
        changed = set()
        for name in names:
            key = "p",name
            p = model.get_parameter(name)
            check(id(p) == before[key][0] and _span(p) == spans[key], "input changed")
            spans[key] = _convert(p,t,npu,shape,device,spans)
            changed.add(key)
        check(_targets(model,t,npu,device,shape,True) == names, "post-load paths")
        after, final = _inventory(model,t,device,names)
        check(set(before)==set(after) and spans==final, "module or storage drift")
        for key, old in before.items():
            current = after[key]
            if key in changed:
                check(old[0]==current[0] and old[1]!=current[1] and old[2:]==current[2:],
                      "parameter replacement")
            else:
                check(old==current, "unrelated parameter or buffer changed")
    return dict(names=names, layers=len(names), shape=list(shape), source_format=ND,
                destination_format=NZ, dtype="bfloat16", exact_roundtrips=len(names),
                last_layer=63, untouched_registered_tensors=len(before)-len(names))


def pack(model):
    """Pack only a freshly loaded, private main TP4 model. Return JSON metadata."""
    import torch
    import torch_npu
    from vllm.distributed import get_tp_group
    check(all(version(k).split("+")[0]=="0.30.0" for k in ("vllm","vllm-ascend")),
          "expected 0.30.0")
    group = get_tp_group()
    rank = torch.npu.current_device()
    # torch_npu 2.10.0.post7 exposes a setter only for allow_internal_format.
    # Do not change global configuration. _matrix checks format 29 after
    # every cast and after installing the packed tensor on the Parameter.
    check(group.world_size==4 and 0<=rank<4 and group.rank_in_group==rank and
          not torch.npu.is_current_stream_capturing(), "expected TP4 before graph capture")
    receipt = _pack(model,torch,torch_npu,torch.device("npu",rank),SHAPE)
    torch.npu.synchronize()
    return dict(receipt,rank=rank)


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
            on_packed(pack(main))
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
