"""S102. Inspect mixed prefill/speculative recurrent state on a real S60 B.

No operand, return value, attention result or dispatch is substituted.
Rank-local private captures are kept with the original owner. The native
manifest can affect which bytes are saved *after* forward, never execution.
"""
from hashlib import sha256
import json

PARENT = "8bb7bdc2ac9d59e54a1a244242956fbd2f1067acd506613f35c03e93b0e0d28d"
LIVE = b'''
_anchor102={}
_seen102={}


def _mixed102(ctx,rows):
    return (ctx.cudagraph_runtime_mode.name=="NONE" and
            any(p<32768 for _,p,q in rows) and
            {q for _,p,q in rows if p>=32768}=={2})


def _watch102(t,runner,snap,call):
    from vllm_ascend.ops import gdn
    layers=getattr(runner.model,"language_model",runner.model).model.layers
    ordered=[i for i in range(len(layers)) if i%4!=3]
    fn=gdn.recurrent_gated_delta_rule

    def observe(q,k,v,cache,**kw):
        i=ordered[len(snap)]
        ref=layers[i].linear_attn.kv_cache[1]
        _need41(cache.data_ptr()==ref.data_ptr() and cache.stride()==ref.stride()
                and cache.shape==ref.shape and cache.dtype==t.float32,"S102 layer")
        slots=_ids41(kw["ssm_state_indices"])
        accepted=_ids41(kw["num_accepted_tokens"])
        _need41(len(slots)==len(set(slots))==len(q)==2*len(accepted)
                and min(slots)>0 and set(accepted)<={1,2},"S102 slots")
        state=_span41(t,cache,_runs41(slots))
        # Capture bytes now. Retaining device views until after the update
        # would silently record the new state twice.
        tensors={}
        def take(key,x):
            tensors[key]=(x.detach().contiguous().view(t.uint8).cpu(),
                          list(x.shape),list(x.stride()),str(x.dtype))
        take("pre",state)
        take("q",q)
        take("k",k)
        take("v",v)
        for key in ("g","beta","actual_seq_lengths","ssm_state_indices","num_accepted_tokens"):
            take(key,kw[key])
        out=fn(q,k,v,cache,**kw)
        take("out",out)
        snap[i]=dict(tensors=tensors,slots=slots,accepted=accepted,scale=float(kw["scale"]),
                     cache_shape=list(cache.shape),cache_stride=list(cache.stride()))
        return out

    gdn.recurrent_gated_delta_rule=observe
    try:
        answer=call()
    finally:
        gdn.recurrent_gated_delta_rule=fn
    _need41(list(snap)==ordered and len(snap)==48,"S102 GDN count")
    return answer


def _hashes102(tensor):
    n=len(tensor)
    x=memoryview(tensor.numpy()).cast("B")
    span=12*128*128*4
    _need41(len(x)==span*n,"S102 state width")
    return [_sha41(x[i:i+span]).hexdigest() for i in range(0,len(x),span)]


def _save102(directory,rank,step,layer,a,b,item):
    dest=directory/("s%d-l%d"%(step,layer))
    dest.mkdir(mode=0o700)
    meta=dict(item,rank=rank,step=step,layer=layer,a_sha=a,b_sha=b,tensors={})
    for key,(cpu,shape,stride,dtype) in item["tensors"].items():
        raw=memoryview(cpu.numpy()).cast("B")
        with (dest/(key+".bin")).open("xb") as f:
            _need41(f.write(raw)==len(raw),"S102 incomplete capture")
        meta["tensors"][key]=dict(shape=shape,stride=stride,dtype=dtype,
                                  sha256=_sha41(raw).hexdigest())
    _need41(meta["tensors"]["post"]["sha256"]==b,"S102 post")
    raw=_json41.dumps(meta,separators=(",",":"),sort_keys=True,allow_nan=False).encode()
    with (dest/"meta.json").open("xb") as f:
        f.write(raw)
    return _sha41(raw).hexdigest()


def _end102(t,root,step,rows,layout,snap,data,pool):
    rank=t.distributed.get_rank()
    folder=root/("slots102-r%d"%rank)
    if rank not in _anchor102:
        pins=("defe22d48dee299a3ea549e5c5eefa0ddce05542dbc1db2a7ed5a639b8b202cd",
              "d9dc942e426077a9e0613402d00b3ca53b88ff4701378d0f7804ed96c94a4a7b",
              "34ae2efe9939d25cfe9e56ffe731252ad300633a997b3740f6218aa76aac7a7b",
              "dd8a8c6caa8689e616985cdd66f1a9f8750277640a65e5550b1b74be504682cf")
        anchor=root.parent.parent/"tw60-c1a.XBCWi3SF"/"Aobs"/"q38_cache41"
        raw=(anchor/("rank-%d.jsonl"%rank)).read_bytes()
        _need41(_sha41(raw).hexdigest()==pins[rank],"S102 native pin")
        _anchor102[rank]=raw.splitlines()
        folder.mkdir(mode=0o700)
        _seen102[rank]=[0,False]
    prior=_anchor102[rank]
    ref=_json41.loads(prior[step]) if step<len(prior) else {}
    same=(ref.get("layout")==layout and ref["mode"]=="NONE"
          and [d for _,d in ref["sequence"]]==[d for _,d in data["sequence"]])
    anchor={i:h for i,k,n,h in ref["states"] if k=="ssm"} if same else {}
    actual={i:h for i,k,n,h in data["states"] if k=="ssm"}
    count=sum(p>=32768 for _,p,q in rows)
    _need41([p>=32768 for _,p,q in rows]==[j<count for j in range(len(rows))],
            "S102 row order")
    line=dict(rank=rank,step=step,layout=layout,count=count,aligned=same,layers=[])
    tasks=[]
    for i,item in snap.items():
        seq=item.pop("logical")
        _need41([d for _,d in seq]==item["accepted"]+[0]*(len(rows)-count)
                and [x for ids,_ in seq[:count] for x in ids]==item["slots"],
                "S102 metadata")
        a,b=anchor.get(i),actual[i]
        changed=a is not None and a!=b
        out=dict(layer=i,logical=seq,changed=changed,header=None)
        for name in ("pre","post"):
            tasks.append((out,name,pool.submit(_hashes102,item["tensors"][name][0])))
        control=count>=24 and not _seen102[rank][1] and i==0
        if changed and _seen102[rank][0]<6 or control:
            out["header"]=_save102(folder,rank,step,i,a,b,item)
            if changed:
                _seen102[rank][0]+=1
            if control:
                _seen102[rank][1]=True
        line["layers"].append(out)
    for out,name,job in tasks:
        out[name]=job.result()
    with (folder/"events.jsonl").open("a") as f:
        print(_json41.dumps(line,separators=(",",":")),file=f)
'''


def render(blob):
    if sha256(blob).hexdigest()!=PARENT:
        raise ValueError("S60 drift")
    for old,new in (
        (b"def _full41(t,runner,ctx,rows,pool):",b"def _full41(t,runner,ctx,rows,pool,snap=None):"),
        (b"        buf=x.detach().contiguous().view(t.uint8).cpu()",b"""        buf=x.detach().contiguous().view(t.uint8).cpu()
        if snap is not None and name=="ssm":
            snap[i]["tensors"]["post"]=(buf,list(x.shape),list(x.stride()),str(x.dtype))"""),
        (b'            add(i,"ssm",state)',b'''            add(i,"ssm",state)
            if snap is not None:
                snap[i]["logical"]=logical'''),
        (b"            answer=old(self,*a,**kw)",b"""            snap=None
            if _os41.getenv("Q38_WEAVE_DIR") and _mixed102(ctx,rows):
                snap={}
                answer=_watch102(torch,self,snap,lambda:old(self,*a,**kw))
            else:
                answer=old(self,*a,**kw)"""),
        (b"        data=_full41(torch,self,ctx,rows,pool)",b"        data=_full41(torch,self,ctx,rows,pool,snap)"),
        (b"        print(_json41.dumps(dict(step=step,layout=layout,",b"""        if snap is not None:
            _end102(torch,where.parent,step,rows,layout,snap,data,pool)
        print(_json41.dumps(dict(step=step,layout=layout,""")):
        if blob.count(old)!=1:
            raise ValueError("S102 anchor")
        blob=blob.replace(old,new)
    out=blob+b"\n"+LIVE
    compile(out,"<S102>","exec")
    return out


def read(root):
    return [sha256((root/("slots102-r%d"%r)/"events.jsonl").read_bytes()).hexdigest()
            for r in range(4)]
