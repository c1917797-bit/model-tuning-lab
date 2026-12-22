"""One diagnostic C run, step 824 only. Pass private versioned Q and mask
to the original single FIA call. Never replace the output or mutate paged KV.
"""
import sys
from pathlib import Path
import allranks30 as prior
from allranks30 import check,digest,w,private,split,live,kv

PIN="7200e2253a3b1d3b0f3ded0aee35e228f9b0b81ce7f4c1201a19bca2f233d3dc"

LIVE=r'''
def _bitsguard30(t,x):
    kind=t.int16 if x.dtype==t.bfloat16 else t.uint8
    return x.detach().cpu().contiguous().view(kind)


def _guardstamp30(t,src,used):
    def ptr(x):
        return x.untyped_storage().data_ptr()
    live={ptr(src[k]) for k in ("key","value","query","atten_mask","block_table")}
    fresh={ptr(used[k]) for k in ("query","atten_mask")}
    _check21(len(fresh)==2 and 0 not in fresh and not live.intersection(fresh) and
             set(used)==set(src) and all(used[k] is src[k] for k in src
             if k not in ("query","atten_mask")),"guard alias or other operand")
    result={}
    for name in ("query","atten_mask"):
        x,y=src[name],used[name]
        _check21(x.shape==y.shape and x.stride()==y.stride() and x.dtype==y.dtype
                 and x.device==y.device and not y.is_inference() and not y.requires_grad,
                 "guard private geometry")
        before=[_version_kv29(z) for z in (x,y)]
        a,b=_bitsguard30(t,x),_bitsguard30(t,y)
        _check21(t.equal(a,b) and before==[_version_kv29(z) for z in (x,y)]
                 and before[1] is not None,"guard bits or versions")
        result[name]=dict(shape=list(x.shape),strides=list(x.stride()),dtype=str(x.dtype),
                          sha256=sha256(a.numpy()).hexdigest(),external=before[0],actual=before[1])
    return result


def _guardcopy30(t,src):
    q,m=src["query"],src["atten_mask"]
    _check21(tuple(q.shape)==(25,6,256) and q.dtype==t.bfloat16
             and tuple(m.shape)==(2048,2048) and m.dtype in (t.uint8,t.int8,t.bool)
             and m.device==q.device,"guard shape")
    used=dict(src)
    versions=[_version_kv29(z) for z in (q,m)]
    with t.inference_mode(False),t.no_grad():
        for k in ("query","atten_mask"):
            x=src[k]
            span=1
            for stride,n in sorted(zip(x.stride(),x.shape)):
                _check21(stride>=span,"guard overlapping view")
                span+=(n-1)*stride
            _check21(span*x.element_size()<=8*1024**2,"guard storage")
            y=t.empty(span,dtype=x.dtype,device=x.device).as_strided(x.shape,x.stride())
            y.copy_(x)
            used[k]=y
    stamp=_guardstamp30(t,src,used)
    _check21(versions==[stamp[k]["external"] for k in ("query","atten_mask")],"guard external")
    return used,stamp
'''


def render(obs):
    check(digest(Path(prior.__file__))==PIN,"unbound allranks")
    site=prior.render(obs)
    body=w.free21.patch(site,w.sha(site),[
        ("            entered=None","            entered=stamp=None\n            actual=kwargs"),
        ("                        entered=_readfull30(t,kwargs,layer)",
         """                        copy30,stamp=_guardcopy30(t,kwargs)
                        entered=_readfull30(t,copy30,layer)
                        actual=copy30"""),
        ("            result=op(*args,**kwargs)","            result=op(*args,**actual)"),
        ("                    cells.append(_hold_kv29(t,kwargs,result,layer,entered))",
         """                    _check21(actual is not kwargs and stamp is not None,"guard bypass")
                    after=_guardstamp30(t,kwargs,actual)
                    cell=_hold_kv29(t,actual,result,layer,entered)
                    cell[1]["guard"]=dict(before=stamp,after=after)
                    cells.append(cell)""")])+LIVE.encode()
    check(body.count(b"result=op(*args,**actual)")==1,"one score")
    compile(body,"<tw_observe.guarded30>","exec")
    return body


def audit_stamp(data):
    g=data["guard"]
    check(set(g)=={"before","after"},"guard receipt")
    for when,observed in (("before",data["pre"]),("after",data)):
        s=g[when]
        check(set(s)=={"query","atten_mask"},"guard scope")
        for name,x in s.items():
            q=name=="query"
            check(x["shape"]==([25,6,256] if q else [2048,2048]) and
                  len(x["strides"])==len(x["shape"]) and all(type(v) is int and v>0 for v in x["strides"])
                  and x["dtype"]==("torch.bfloat16" if q else observed["mask_dtype"])
                  and kv.review.valid(x["sha256"]) and (q or x["sha256"]==observed["mask"])
                  and (x["external"] is None or type(x["external"]) is int and x["external"]>=0)
                  and type(x["actual"]) is int and x["actual"]>=0,"guard data")
            counters=observed["q_versions"] if q else [observed[k][2] for k in
                                                        ("versions_before","versions_after")]
            check(counters==[x["actual"]]*2,"different actual version")
    return g["before"]==g["after"]


def extract(ctx,owner,arm,rows):
    result=prior.extract(ctx,owner,arm,rows)
    result.update(private_inputs=["query","atten_mask"],guard_complete=False,guard_calls=0,
                  external_unreadable=None,version_scope="actual FIA operands")
    if result["complete"]:
        cells=[c["logical_kv"] for r in result["ranks"] for c in r["layers"]]
        ok=[audit_stamp(d) for d in cells]
        missing={k:sum(d["guard"]["before"][k]["external"] is None for d in cells)
                 for k in ("query","atten_mask")}
        passed=len(cells)==64 and all(ok)
        result.update(guard_complete=passed,guard_calls=len(cells),external_unreadable=missing,
                      exact=result["exact"] and passed)
    return result


if __name__=="__main__":
    check(sys.argv[1:3] in ([a,"C"] for a in ("plan","run","audit")),"C only")
    private(split.main,audit=live.checked)(sys.modules[__name__])
