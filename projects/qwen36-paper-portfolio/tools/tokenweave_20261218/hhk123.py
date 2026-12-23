"""S123. Reuse the fixed HHK layout from HA-NPU and S122 on real mixed steps.

The only substitution is the stateless, already gathered FLA adapter call.
Convolution, spec recurrence, state scatter and the model run only once.
No throughput or full long-context numerical claim from this observer.
"""
from hashlib import sha256
import json
from pathlib import Path


LIVE = rb'''
from contextlib import contextmanager as _context123

_sessions123 = {}


def _need123(ok, reason):
    if not ok:
        raise RuntimeError("S123 "+reason)


def _rows123(widths):
    return (0<len(widths)<=32 and all(type(x) is int and x>0 for x in widths)
            and 7168<=sum(widths)<=8064 and min(widths)<=2 and max(widths)>256)


def _cu123(widths):
    cu=[0]
    for width in widths:
        if width>2:
            cu.append(cu[-1]+width)
    return cu


def _spec123(cu):
    n=cu[-1]
    shapes=[[1,n,4,128],[1,n,4,128],[1,n,12,128],[1,n,12],[1,n,12],
            [len(cu)-1,12,128,128]]
    return shapes, [shapes[2],shapes[5]]


def _reason123(t,kw,widths,cu):
    fields=("q","k","v","g","beta","initial_state")
    if set(kw)!=set(fields)|{"prebuilt_meta","scale","fused_fwd"}:
        return "arguments"
    meta=kw["prebuilt_meta"]
    if (meta is None or getattr(meta,"keep_meta",None) is not None
            or not callable(kw["fused_fwd"]) or kw["scale"]!=128**(-0.5)):
        return "dispatch"
    if 1 in widths or tuple(meta.cu_seqlens_host)!=tuple(cu):
        return "segments"
    xs=[kw[name] for name in fields]
    shapes,_=_spec123(cu)
    if not all(t.is_tensor(x) and list(x.shape)==s and x.device==xs[0].device
               and x.dtype==(t.float32 if i in (3,5) else t.bfloat16)
               for i,(x,s) in enumerate(zip(xs,shapes))):
        return "abi"
    if xs[0].device.type!="npu" or any(tuple(x.stride()[1:])!=(128,cu[-1]*128,1)
                                       for x in xs[:3]):
        return "layout"
    return None


def _hhk123(t,norm,q,k,v,g,beta,initial_state,scale,prebuilt_meta,fused_fwd):
    qh=norm(q.transpose(1,2).contiguous()).contiguous()
    kh=norm(k.transpose(1,2).contiguous()).contiguous()
    vh=v.transpose(1,2).contiguous()
    state=initial_state.transpose(-1,-2).contiguous()
    out,final,*_=fused_fwd(qh,kh,vh,g.contiguous(),beta.contiguous(),
        initial_state=state,output_final_state=True,chunk_size=64,
        cu_seqlens=prebuilt_meta.cu_seqlens_host,
        chunk_indices=prebuilt_meta.chunk_indices_chunk64_host,
        scale=scale,layout="BNSD",use_exp2=False,use_qk_l2norm_in_kernel=False,
        allow_neg_eigval=False,disable_recompute=True,state_v_first=False)
    return out,final.transpose(-1,-2).contiguous()


def _compare123(t,a,b):
    _need123(len(a)==len(b)==2,"output count")
    result=[]
    for x,y,dtype,bits in zip(a,b,(t.bfloat16,t.float32),(t.int16,t.int32)):
        _need123(x.shape==y.shape and x.device==y.device and x.dtype==y.dtype==dtype,"output ABI")
        result.extend(((x.contiguous().view(bits)!=y.contiguous().view(bits)).sum(dtype=t.int32),
                       (~t.isfinite(x)).sum(dtype=t.int32),(~t.isfinite(y)).sum(dtype=t.int32)))
    return t.stack(result).cpu().tolist()


def _bind123(t,dev,gdn):
    from pathlib import Path
    from hashlib import sha256
    import inspect
    from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
    from vllm_ascend.device import device_op
    def digest(p):
        return sha256(Path(p).read_bytes()).hexdigest()
    pins=[digest(gdn.__file__),digest(device_op.__file__),digest(inspect.getsourcefile(l2norm_fwd))]
    _need123(dev is device_op.BaseDeviceAdaptor and
             inspect.unwrap(dev.fla_gdn_prefill).__module__==device_op.__name__ and
             _pins123(pins),"adapter binding")
    return l2norm_fwd,pins


def _pins123(pins):
    return (len(pins)==3 and pins[:2]==[
        "5e3b0fb0d9fd71bdcf64fdd5f0e182f12041e291b0122b638613ada2f53224ed",
        "f4392f346816c85f138d7e033a924c6b628ae684cd4fcd7a6d8818518351b5c9"]
        and pins[2] in ("520f4513ef4fc97e6b88dc07877cca8e29da0d34e44673fe989e3af002d86381",
                        "07657e33f2240cf39e8dec9991d00022181b43946a8c1497c6c236bf4c230126"))


@_context123
def _install123(t,root,step,rows,ctx):
    if ctx.cudagraph_runtime_mode.name!="NONE" or getattr(ctx,"capturing",False):
        yield
        return
    widths=[int(w) for _,_,w in rows]
    if not _rows123(widths) or t.npu.is_current_stream_capturing():
        yield
        return
    import json,os
    from hashlib import sha256
    from tw_capture import View,physical
    from vllm_ascend.ops import gdn
    from vllm_ascend.attention import attention_v1 as backend
    if backend._EXTRA_CTX.capturing or backend._EXTRA_CTX.is_draft_model:
        yield
        return
    rank=t.distributed.get_rank()
    pid=os.getpid()
    file=root/("hhk123-r%d.jsonl"%rank)
    session=(str(file),rank,pid)
    dev=gdn.DeviceOperator
    if session not in _sessions123:
        _need123(t.distributed.get_world_size()==4 and rank in range(4)
                 and rank==t.npu.current_device() and physical(rank)==rank+2,"device")
        norm,pins=_bind123(t,dev,gdn)
        state=dict(norm=norm,pins=pins,dev=dev,seen=set(),step=0)
        _sessions123[session]=state
    state=_sessions123[session]
    _need123(dev is state["dev"] and step>state["step"] and not file.is_symlink(),
             "step, path or adapter drift")
    cu=_cu123(widths)
    spec=sum(n<=2 for n in widths)
    entry=dict(step=step,rank=rank,pid=pid,widths=widths,spec=spec,cu=cu,
        layout=sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest(),
        pins=state["pins"],count=0,taken=0,checked=0,checks=[],fallback={},uses=[],
        completed=False)
    def adapter(*args,**kw):
        entry["count"]+=1
        reason="positional" if args else _reason123(t,kw,widths,cu)
        if reason:
            fb=entry["fallback"]
            fb[reason]=fb.get(reason,0)+1
            return dev.fla_gdn_prefill(*args,**kw)
        fields=("q","k","v","g","beta","initial_state")
        strides=tuple(tuple(kw[k].stride()) for k in fields)
        key=(tuple(cu),strides)
        new=key not in state["seen"]
        if new:
            # The stock adapter and HHK each pack a separate FP32 state.
            # Neither invokes the outer state writer.
            ref=dev.fla_gdn_prefill(**dict(kw,initial_state=kw["initial_state"].clone()))
        answer=_hhk123(t,state["norm"],**kw)
        shape=[list(x.shape) for x in answer]
        _need123(shape==_spec123(cu)[1] and answer[0].dtype==t.bfloat16
                 and answer[1].dtype==t.float32 and all(x.device==kw["q"].device for x in answer),
                 "candidate ABI")
        if new:
            counts=_compare123(t,ref,answer)
            entry["checked"]+=1
            entry["checks"].append(dict(call=entry["count"],diff=counts[::3],
                    native_nonfinite=counts[1::3],candidate_nonfinite=counts[2::3]))
            _need123(not any(counts),"native BF16/FP32 disagreement")
            state["seen"].add(key)
        prev=entry["uses"][-1] if entry["uses"] else None
        if prev is None or prev["stride"]!=strides or prev["first"]+prev["count"]!=entry["count"]:
            entry["uses"].append(dict(first=entry["count"],count=0,stride=strides,
                input=[list(kw[k].shape) for k in fields],output=shape))
        entry["uses"][-1]["count"]+=1
        entry["taken"]+=1
        return answer
    gdn.DeviceOperator=View(dev,fla_gdn_prefill=adapter)
    try:
        yield
        entry["completed"]=True
    finally:
        gdn.DeviceOperator=dev
        entry["path"]=("native" if not entry["taken"] else
                       "HHK" if entry["count"]==entry["taken"] else "mixed")
        with file.open("a" if state["step"] else "x",encoding="utf-8") as f:
            print(json.dumps(entry,allow_nan=False,separators=(",",":")),file=f)
        state["step"]=step
'''
exec(LIVE)


def _check(ok, label):
    if not ok:
        raise ValueError("S123 "+label)


def _traces(root, rank, pid):
    """If the S60 companion trace exists, bind every logged step to the worker."""
    cache = root/"q38_cache41"
    if not cache.exists():
        return None
    log = cache/("rank-%d.jsonl"%rank)
    _check(not cache.is_symlink() and not log.is_symlink(), "linked cache")
    result = {}
    with log.open(encoding="utf-8") as file:
        head = json.loads(next(file))
        _check((head["rank"],head["physical"],head["pid"]) == (rank,rank+2,pid)
               and head["candidate"] is True, "worker identity")
        for i,line in enumerate(file,1):
            step = json.loads(line)
            _check(step["step"] == i, "worker sequence")
            result[i] = (step["layout"],step["mode"])
    return result


def _audit(rows, rank, cache):
    import re
    seen = set()
    signature = []
    tally = dict(calls=0,taken=0,checked=0,fallback=0)
    previous = 0
    for row in rows:
        step, widths, cu = row["step"],row["widths"],row["cu"]
        _check(type(step) is int and step>previous and row["rank"]==rank
               and row["pid"]==rows[0]["pid"] and row["pid"]>0
               and row["completed"] is True and _pins123(row["pins"])
               and re.fullmatch("[0-9a-f]{64}",row["layout"]), "incomplete step or identity")
        previous = step
        if cache is not None:
            _check(cache.get(step)==(row["layout"],"NONE"), "cache step or graph")
        _check(_rows123(widths) and cu==_cu123(widths)
               and row["spec"]==sum(n<=2 for n in widths), "mixed geometry")
        n = row["count"]
        _check(n==48 and all(k in ("arguments","dispatch","segments","abi","layout","positional")
                              and type(v) is int and v>0 for k,v in row["fallback"].items()),
               "layer coverage")
        expected = []
        taken = 0
        end = 0
        for use in row["uses"]:
            first, count = use["first"], use["count"]
            _check(type(count) is int and count>0 and type(first) is int
                   and end<first<=n-count+1, "layer interval")
            end = first+count-1
            stride = use["stride"]
            inputs, outputs = _spec123(cu)
            _check(1 not in widths and use["input"]==inputs and use["output"]==outputs
                   and len(stride)==6 and all(len(s)==len(shape) and
                   all(type(v) is int and v>=0 for v in s) for s,shape in zip(stride,inputs))
                   and all(s[1:]==[128,cu[-1]*128,1] for s in stride[:3]), "FLA ABI")
            key = tuple(cu),tuple(map(tuple,stride))
            if key not in seen:
                seen.add(key)
                expected.append(first)
            taken += count
        _check(len(expected)==row["checked"] and expected==[e["call"] for e in row["checks"]]
               and all(e[key]==[0,0] for e in row["checks"]
                       for key in ("diff","native_nonfinite","candidate_nonfinite")), "native check")
        path = "native" if not taken else "HHK" if taken==n else "mixed"
        _check(row["path"]==path and taken==row["taken"] and
               sum(row["fallback"].values())==n-taken, "dispatch count")
        tally["calls"]+=n
        tally["taken"]+=taken
        tally["checked"]+=len(expected)
        tally["fallback"]+=n-taken
        signature.append({k:v for k,v in row.items() if k not in ("rank","pid")})
    return signature,dict(tally,rank=rank,pid=rows[0]["pid"],steps=len(rows),
                          geometries=len(seen),cache_bound=cache is not None)


def read(root):
    """Verify coverage independently on all four TP shards. Never a timing gate."""
    root = Path(root)
    ranks = []
    binding = None
    for rank in range(4):
        file = root/("hhk123-r%d.jsonl"%rank)
        _check(file.is_file() and not file.is_symlink(), "missing or linked log")
        raw = file.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        _check(rows and raw.endswith(b"\n"), "truncated log")
        sig, report = _audit(rows,rank,_traces(root,rank,rows[0]["pid"]))
        _check(binding is None or binding==sig,"rank disagreement")
        binding = sig
        ranks.append(dict(report,sha256=sha256(raw).hexdigest()))
    _check(len({r["pid"] for r in ranks})==4, "duplicated worker")
    totals = {k:sum(r[k] for r in ranks) for k in ("calls","taken","checked","fallback")}
    return dict(**totals,ranks=ranks,steps=len(binding),geometries=ranks[0]["geometries"],
                active=bool(totals["taken"]),formal=False,numerical_gate_passed=False)
