"""Preserve original FIA ordering and all KV views. Reuse exactly one
versioned query and mask pair per rank for this observed step. Service
diagnostic only. Do not select or substitute any reference response.
"""
from pathlib import Path
import sys
import stream31 as stream
import guarded30 as guard
from batch31 import check,digest,w,private,split,LAYERS

PINS={stream:"01b2a5e65f6a09216d50a6767b0f0f7387fb6f9f2084f317981caff811f510dc",
      guard:"f58f34d0a7e15558119f09896bd3535796f87512e119579f9cc9b1afd4b22bbe"}

LIVE=r'''
def _reuse31(t,state,kw,layer):
    _check21(layer==3+4*state.get("calls",0),"guard order")
    if not state:
        used,before=_guardcopy30(t,kw)
        state.update(query=used["query"],mask=used["atten_mask"],stream=t.npu.current_stream(),
                     calls=0,ptr=[used[n].data_ptr() for n in ("query","atten_mask")])
    else:
        _check21(state["stream"]==t.npu.current_stream(),"guard stream")
        used=dict(kw,query=state["query"],atten_mask=state["mask"])
        x,y=kw["query"],used["query"]
        _check21(x.shape==y.shape and x.stride()==y.stride() and x.dtype==y.dtype
                 and x.device==y.device,"guard current Q")
        with t.inference_mode(False),t.no_grad():
            y.copy_(x)
        before=_guardstamp30(t,kw,used)
    _check21(state["ptr"]==[used[n].data_ptr() for n in ("query","atten_mask")],"guard reuse")
    state["calls"]+=1
    return used,before
'''

HOOK=r'''        def fia(*args,**kwargs):
            if _thread26()!=thread or t.npu.is_current_stream_capturing():
                return op(*args,**kwargs)
            _check21(not args and len(cells)<16 and layer==3+4*len(cells)
                     and self._layer_name=="language_model.model.layers.%d.self_attn.attn"%layer,
                     "pinned full batch layer")
            info31=_prestream31(t,writers31,layer,kwargs)
            used,stamp=_reuse31(t,reuse31,kwargs,layer)
            entered=_enter31(t,used,layer)
            _bindstream31(t,writers31,layer,info31,entered)
            result=op(**used)
            info31["exit"]=_stream31(t)
            info31["ready_after_call"]=_event31(writers31.get(layer,{}).get("event"))
            cell=_exit31(t,used,result,layer,entered)
            post=_enter31(t,used,layer)
            b=entered[0]["batch31"]
            mirror=post[0]["batch31"]
            after=[{k:v for k,v in x.items() if k!="score"} for x in b["slots"]]
            _check21(after==mirror["slots"] and b["mask"]==mirror["mask"] and
                     b["mask_dtype"]==mirror["mask_dtype"] and b["table_dtype"]==mirror["table_dtype"]
                     and entered[1:]==post[1:] and mirror["versions"]==b["versions"][:2],
                     "full post-input drift")
            rec=cell[1]
            rec["guard"]=dict(before=stamp,after=_guardstamp30(t,kwargs,used))
            rec["stream31"]=info31
            rec["reuse31"]=dict(index=reuse31["calls"],post=mirror["slots"],stable=True)
            cells.append(cell)
            return result
'''


def render(obs):
    for module,pin in PINS.items():
        check(digest(Path(module.__file__))==pin,"pin31 source")
    site=stream.render(obs)
    start=site.index(b"        def fia(*args,**kwargs):")
    end=site.index(b"        # The wrapper applies",start)
    check(site[start:end].count(b"result=op(*args,**kwargs)")==1,"pin31 parent site")
    body=w.free21.patch(site,w.sha(site),[
        (site[start:end].decode(),HOOK),
        ("    writers31=_writer31(stack,t,cls,bound,thread,report,View)",
         "    reuse31={}\n    writers31=_writer31(stack,t,cls,bound,thread,report,View)")])
    body+=(guard.LIVE+LIVE).encode()
    check(body.count(b"result=op(**used)")==1,"one native invocation")
    compile(body,"<tw_observe.pin31>","exec")
    return body


def validate(layers):
    check([f["layer"] for f in layers]==list(LAYERS),"ordinary layer order")
    counts=[]
    for i,layer in enumerate(layers):
        d=layer["logical_kv"]
        post=d["reuse31"]
        b=d["pre"]["batch31"]
        check(guard.audit_stamp(d) and post["index"]==i+1 and post["stable"] is True and
              post["post"]==[{k:v for k,v in x.items() if k!="score"} for x in b["slots"]]
              and len(post["post"])==13,"post slots or guard")
        a=d["guard"]["before"]
        counts.append([a[k]["actual"] for k in ("query","atten_mask")])
    check(all(q==counts[0][0]+j and m==counts[0][1] for j,(q,m) in enumerate(counts)),
          "expected one Q write per layer, mask immutable")
    return counts


def extract(ctx,owner,arm,rows):
    data=stream.extract(ctx,owner,arm,rows)
    data.update(all_slot_pre_only=False,pin_complete=False,version_scope="private Q/mask, live K/V/table",
                timing_credit=False,diagnostic=True)
    if data["complete"]:
        counts=[validate(rank["layers"]) for rank in data["ranks"]]
        data.update(pin_complete=True,version_sequence=counts,
                    exact=bool(data["exact"] and data["stream_exact"]))
    return data


if __name__=="__main__":
    check(sys.argv[2:3]==["C"],"only combo C")
    private(split.main,audit=stream.checked)(sys.modules[__name__])
