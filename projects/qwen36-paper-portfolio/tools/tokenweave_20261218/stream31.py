"""One real step including cache writer, consumer streams and score heads.
Only record/query an untimed diagnostic event. No wait or replay is inserted.
"""
import json
from pathlib import Path
import sys
import batch31 as batch
from batch31 import check,digest,w,private,split,live,kv,pair,LAYERS

PIN="e1c49d9222283a6c20f46001d0ff1ddcf99ad94599d85d7122b5f7dcbb036a57"
ATT="bea4e410f797557e29cedbb495024147606e74b0e056d725194760ca69296eba"
LIVE=r'''
def _stream31(t):
    s=t.npu.current_stream()
    for attr in ("stream_id","npu_stream","_as_parameter_"):
        value=getattr(s,attr,None)
        value=getattr(value,"value",value)
        if isinstance(value,int):
            return dict(device=int(t.npu.current_device()),key=attr,
                        stream=sha256(str(value).encode()).hexdigest(),
                        capturing=bool(t.npu.is_current_stream_capturing()))
    raise RuntimeError("no native stream id")


def _bridge31(t,step):
    try:
        from vllm import forward_context
        return dict(step=step,context=_signature26(forward_context.get_forward_context()),
                    stream=_stream31(t))
    except Exception as exc:
        return dict(step=step,error=type(exc).__name__)


def _event31(event):
    try:
        return bool(event.query())
    except Exception:
        return None


def _writer31(stack,t,cls,bound,thread,report,View):
    from types import FunctionType
    data={}
    def hook(name,base):
        device=base.__globals__["DeviceOperator"]
        op=device.reshape_and_cache
        @wraps(base)
        def wrapper(self,*a,**kw):
            if _thread26()!=thread or id(self) not in bound or t.npu.is_current_stream_capturing():
                return base(self,*a,**kw)
            layer=bound[id(self)]
            item=data.setdefault(layer,dict(methods=[],writes=[]))
            item["methods"].append(name)
            def write(*args,**kwargs):
                desc=dict(method=name)
                item["writes"].append(desc)
                try:
                    desc["entry"]=_stream31(t)
                    _check21(not args and all(k in kwargs for k in ("key","value","key_cache",
                             "value_cache","slot_mapping","use_bnsd")),"cache ABI")
                    slots=kwargs["slot_mapping"]
                    _check21(slots.ndim==1 and len(slots)>=25 and slots.dtype in (t.int32,t.int64),
                             "cache slots")
                    item["slots"]=slots[:25].detach()
                    item["v"]=_version_kv29(slots)
                    item["ptrs"]=[kwargs[k].data_ptr() for k in ("key_cache","value_cache")]
                    desc.update(shape=[list(kwargs[k].shape) for k in ("key","value")],
                                mapping_shape=list(slots.shape),use_bnsd=bool(kwargs["use_bnsd"]),
                                fields=sorted(kwargs))
                except Exception as exc:
                    _error26(report,"cache_abi",exc)
                result=op(*args,**kwargs)
                try:
                    desc["exit"]=_stream31(t)
                    ev=t.npu.Event(enable_timing=False)
                    ev.record()
                    item["event"]=ev
                    desc["recorded"]=True
                except Exception as exc:
                    desc["event_error"]=type(exc).__name__
                return result
            local=FunctionType(base.__code__,dict(base.__globals__,
                               DeviceOperator=View(device,reshape_and_cache=write)),
                               base.__name__,base.__defaults__,base.__closure__)
            local.__kwdefaults__=base.__kwdefaults__
            return local(self,*a,**kw)
        return wrapper
    for name in ("reshape_and_cache","do_kv_cache_update"):
        base=getattr(cls,name,None)
        if base is not None and "DeviceOperator" in getattr(base,"__globals__",{}):
            stack.enter_context(_replace26(cls,name,hook(name,base)))
    return data


def _prestream31(t,data,layer,kw):
    item=data.get(layer,{})
    desc=dict(layer=layer,methods=item.get("methods",[]),writes=item.get("writes",[]),
              pre=_stream31(t),ready_before_probe=_event31(item.get("event")),
              slots_valid=False,cache_bound=item.get("ptrs")==[kw[k].data_ptr() for k in ("key","value")],
              metadata=dict(layout=kw["input_layout"],heads=kw["num_heads"],kv_heads=kw["num_key_value_heads"],
                            mode=kw["sparse_mode"],scale=kw["scale"],block_size=kw["block_size"],
                            shape=list(kw["query"].shape),dtype=str(kw["query"].dtype),
                            strides=[list(kw[k].stride()) for k in _FIELDS31]))
    return desc


def _bindstream31(t,data,layer,desc,entered):
    item=data.get(layer,{})
    if "slots" in item:
        slots=item["slots"]
        actual=slots.cpu().tolist()
        targets=entered[0]["batch31"]["writes31"]
        desc.update(slot_digest=digest(actual),slot_versions=[item["v"],_version_kv29(slots)],
                    slots_valid=len(actual)==25 and len(set(actual))==25 and digest(actual)==targets)
    desc.update(ready_at_call=_event31(item.get("event")),consumer=_stream31(t))


def _heads31(t,x):
    host=x.detach().cpu().contiguous()
    rows=_pair29(t,host)
    heads=[[sha256(z.view(t.int16).numpy()).hexdigest() for z in row] for row in host]
    return rows,heads
'''


def render(obs):
    check(digest(Path(batch.__file__))==PIN and kv.base.r.ATTENTION==ATT,"stream sources")
    site=batch.render(obs)
    body=w.free21.patch(site,w.sha(site),[
        ('    @wraps(old)\n    def forward(self,*args,**kwargs):\n        global _dispatch26',
         '''    bridge31=[]
    @wraps(old)
    def forward(self,*args,**kwargs):
        global _dispatch26
        if cells["serial"].cell_contents==822:
            result=old(self,*args,**kwargs)
            bridge31.append(_bridge31(torch,823))
            return result'''),
        ("        _dispatch26=report","        _dispatch26=report\n        report['bridge31']=bridge31+[_bridge31(torch,824)]"),
        ('    impl=cls.forward_fused_infer_attention','    impl=cls.forward_fused_infer_attention'),
        ('    _check21(sorted(bound.values())==list(range(3,64,4)),"layers")',
         '''    _check21(sorted(bound.values())==list(range(3,64,4)),"layers")
    writers31=_writer31(stack,t,cls,bound,thread,report,View)'''),
        ('                        entered=_enter31(t,kwargs,layer)',
         '''                        info31=_prestream31(t,writers31,layer,kwargs)
                        entered=_enter31(t,kwargs,layer)
                        _bindstream31(t,writers31,layer,info31,entered)'''),
        ('                    cells.append(_exit31(t,kwargs,result,layer,entered))',
         '''                    info31["exit"]=_stream31(t)
                    info31["ready_after_call"]=_event31(writers31.get(layer,{}).get("event"))
                    cell=_exit31(t,kwargs,result,layer,entered)
                    cell[1]["stream31"]=info31
                    cells.append(cell)'''),
        ('    slots=[]\n    for i,n in enumerate(_KV29):','    slots=[]\n    writes31=[]\n    for i,n in enumerate(_KV29):'),
        ('        sha=sha256(table[i].numpy()).hexdigest()',
         '        writes31.extend(pages[r//128]*128+r%128 for r in range(n-width,n))\n        sha=sha256(table[i].numpy()).hexdigest()'),
        ('target["batch31"]=dict(slots=slots,','target["batch31"]=dict(writes31=digest(writes31),slots=slots,'),
        ('    scores=_pair29(t,result[0].detach())','    scores,batch["heads31"]=_heads31(t,result[0])')])
    body+=LIVE.encode()
    check(body.count(b"result=op(*args,**kwargs)")==2,"one writer site and one score site")
    compile(body,"<tw_observe.stream31>","exec")
    return body


def stream_ok(s,rank):
    return (s.get("device")==rank and kv.review.valid(s.get("stream")) and
            s.get("key") in ("stream_id","npu_stream","_as_parameter_") and s.get("capturing") is False)


def summarize(layer,rank):
    d=layer["logical_kv"]
    s=d["stream31"]
    h=d["pre"]["batch31"]["heads31"]
    check(len(h)==25 and all(len(row)==6 and all(kv.review.valid(x) for x in row) for row in h),
          "score heads")
    writers=s["writes"]
    ok=len(writers)==1
    z=writers[0] if ok else {}
    names=z.get("method") in ("reshape_and_cache","do_kv_cache_update") and z.get("method") in s["methods"]
    streams=[z.get("entry",{}),z.get("exit",{}),s["pre"],s["consumer"],s["exit"]]
    linked=ok and all(stream_ok(v,rank) for v in streams)
    same=linked and all(x==streams[0] for x in streams)
    slots=s["slots_valid"] and s["slot_digest"]==d["pre"]["batch31"]["writes31"]
    versions=s.get("slot_versions",[])
    stable=len(versions)==2 and versions[0]==versions[1] and type(versions[0]) is int and versions[0]>=0
    complete=bool(linked and names and slots and s["cache_bound"] and z.get("recorded") is True
                  and s["layer"]==layer["layer"] and "shape" in z)
    return dict(complete=complete,same_stream=same,slot_versions_readable_and_stable=stable,
                eligible=complete and same and stable,write_count=len(writers),
                cross_stream_dependency_proven=False)


def extract(ctx,owner,arm,rows):
    result=batch.extract(ctx,owner,arm,rows)
    result.update(stream_complete=False,stream_exact=False,transition="823 model exit to 824 model entry")
    if result["complete"]:
        root=owner/("Aobs" if ctx.arm=="A" else "Bobs")/"q38_observe"
        transitions=[]
        items=[]
        for rank,r in enumerate(result["ranks"]):
            p=root/f"sample-{rank}.jsonl"
            raw=p.read_bytes()
            check(w.sha(raw)==arm["summary"]["trace_sha256"][p.name],"stream trace")
            bridge=json.loads(raw.splitlines()[824])["witness29"]["bridge31"]
            valid=([v["step"] for v in bridge]==[823,824] and all(stream_ok(v.get("stream",{}),rank)
                   and v.get("context",{}).get("mode") is not None for v in bridge))
            transitions.append(dict(rank=rank,physical=rank+2,trace=bridge,valid=valid,
                                    same_stream=valid and bridge[0]["stream"]==bridge[1]["stream"]))
            for entry in r["layers"]:
                info=summarize(entry,rank)
                entry["stream_summary"]=info
                items.append(info)
        ok=len(items)==64 and all(t["valid"] for t in transitions) and all(j["complete"] for j in items)
        result.update(stream_complete=ok,stream_exact=ok and all(j["eligible"] for j in items),
                      transitions=transitions,same_stream_count=sum(j["same_stream"] for j in items))
    return result


def compare(left,right):
    out=batch.compare(left,right)
    out.update(first_head=None,stream_complete=[x["stream_complete"] for x in (left,right)])
    if not out.get("boundary_comparable"):
        return out
    for i,layer in enumerate(LAYERS):
        for rank,r in enumerate(out["ranks"]):
            a,b=[s["ranks"][rank]["layers"][i]["logical_kv"] for s in (left,right)]
            x,y=[d["pre"]["batch31"]["heads31"] for d in (a,b)]
            diffs=[[h for h in range(6) if x[j][h]!=y[j][h]] for j in range(25)]
            r["layers"][i].update(head_differences=diffs,streams=[a["stream31"],b["stream31"]])
            if out["first_head"] is None and any(diffs):
                j=next(z for z,d in enumerate(diffs) if d)
                out["first_head"]=dict(layer=layer,rank=rank,physical=rank+2,flat=j,slot=j//2,heads=diffs[j])
    out["comparable"]=out["comparable"] and left["stream_exact"] and right["stream_exact"]
    return out


def checked(job,owner):
    result=live.checked(job,owner)
    result["batch_ordered_exact"]=result["ordered_exact"]
    result["ordered_exact"]=bool(result["ordered_exact"] and result["extra"]["probe"]["stream_exact"])
    return result


if __name__=="__main__":
    me=sys.modules[__name__]
    if sys.argv[1:2]==["compare"]:
        check(len(sys.argv)==4 and digest(Path(pair.__file__))==live.PAIR,"comparison source")
        res=private(pair.compare,w=me)(*(json.loads(Path(p).read_bytes()) for p in sys.argv[2:]))
        print(json.dumps(res,sort_keys=True,allow_nan=False))
        if not res["comparable"]:
            raise SystemExit(2)
    else:
        check(sys.argv[2:3] in (["A"],["P"],["C"]),"A/P/C only")
        private(split.main,audit=checked)(me)
