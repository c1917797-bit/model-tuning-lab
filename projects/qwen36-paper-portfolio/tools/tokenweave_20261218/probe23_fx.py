"""Observer extension for the real first decoder layer's output projection.

Appended to the first-emission observer. No optimizer registration, altered
model output, collective replay, or task scheduling policy. Local copies of
selected BF16 rows die after hashing. Measurement overhead is diagnostic.
"""
from functools import wraps as _wrap23
from hashlib import sha256 as _sha23
import json as _json23
import os as _os23
from pathlib import Path as _Path23
from threading import get_ident as _ident23


LENGTH23=65536
ANCHORS23=(0,*range(7167,LENGTH23,7168),65408,65535)
SCHEMA23="q38.proj23.v1"


def _need23(ok,label):
    if not ok:
        raise RuntimeError("projection observer "+label)


def _plan23(layout):
    """Output ordered pairs of request-local and unpermuted matrix positions."""
    entries=[]
    offset=0
    pre=0
    for slot,(key,start,q) in enumerate(layout):
        if start<LENGTH23:
            pre+=1
            for pos in ANCHORS23:
                if start<=pos<start+q:
                    entries.append(dict(key=key,pos=pos,slot=slot,start=start,q=q,
                                        row=offset+pos-start))
        offset+=q
    eligible=(0<pre<len(layout) and 7168<=offset<=8064 and offset%2==0
              and max(x[2] for x in layout)>256)
    return entries,offset,eligible


def _fingerprint23(layout):
    return _sha23(_json23.dumps(layout,separators=(",",":")).encode()).hexdigest()


class _Frame23:
    """Keep temporaries live until the real forward has joined the data streams."""
    def __init__(self,t,weight,entries,n,group):
        self.t,self.weight,self.entries,self.n,self.group=t,weight,entries,n,group
        self.pending=None
        self.pieces=0
        self.calls=0
        self.copies=[]
        self.order=None
        self.thread=_ident23()

    def row(self,tensor,i,width):
        _need23(tensor.ndim==2 and tensor.shape[1]==width and 0<=i<len(tensor)
                and tensor.dtype==self.t.bfloat16,"BF16 projection ABI")
        return tensor[i].detach().clone()

    def gemm(self,op,*args,**kw):
        w=args[1] if len(args)>1 else kw["weight"]
        if w.data_ptr()!=self.weight:
            return op(*args,**kw)
        _need23(self.pending is None and _ident23()==self.thread,"unexpected projection")
        x=args[0] if args else kw["input"]
        n=len(x)
        if self.order is not None:
            _need23(self.pieces<3 and self.sizes[self.pieces]==n,"wrong projection slice")
        else:
            _need23(self.pieces==0 and self.n<=n<=8064,"native projection count")
            for r in self.entries:
                r.update(piece=0,local=r["row"],length=n)
        rows=[(r,self.row(x,r["local"],1536)) for r in self.entries if r["piece"]==self.pieces]
        out=op(*args,**kw)
        _need23(len(out)==n,"projected rows")
        self.pending=(out.data_ptr(),n,rows)
        return out

    def reduce(self,op,*args,**kw):
        if self.pending is None:
            return op(*args,**kw)
        ptr,n,rows=self.pending
        x=args[0] if args else kw["tensor"]
        if self.order is None:
            group=args[1] if len(args)>1 else kw["group_name"]
            _need23(group==self.group,"native TP group")
        _need23(ptr==x.data_ptr() and n==len(x),"unmatched first-layer GEMM")
        local=[self.row(x,r["local"],5120) for r,_ in rows]
        out=op(*args,**kw)
        _need23(len(out)==n,"reduced rows")
        for (r,inp),before in zip(rows,local):
            self.copies.append((r,inp,before,self.row(out,r["local"],5120)))
        self.pending=None
        self.pieces+=1
        return out

    def split(self,compute,t,d,ar,norm,order,k,stream,*args,**kw):
        if self.thread!=_ident23() or d["wo"].data_ptr()!=self.weight:
            return compute(t,d,ar,norm,order,k,stream,*args,**kw)
        from tw_capture import View
        _need23(self.calls==0 and order is not None and stream is not None
                and not d["packed_in"] and d["packed_out"]
                and k==((self.n+576)//1152)*384 and len(d["x"])==self.n,
                "three-piece producer")
        self.calls+=1
        self.order=order
        self.sizes=(k,k,self.n-2*k)
        inv=order[1].detach().cpu().tolist()
        _need23(len(inv)==self.n,"inverse length")
        for r in self.entries:
            j=inv[r["row"]]
            piece=min(j//k,2)
            r.update(piece=piece,local=j-piece*k,length=self.sizes[piece])
        def linear(*a,**b):
            return self.gemm(t.nn.functional.linear,*a,**b)
        def reduce(x):
            return self.reduce(ar,x)
        proxy=View(t,nn=View(t.nn,functional=View(t.nn.functional,linear=linear)))
        return compute(proxy,d,reduce,norm,order,k,stream,*args,**kw)

    def invoke(self,forward,split):
        if split:
            import tw_lean
            old=tw_lean.compute
            @_wrap23(old)
            def capture(*a,**k):
                return self.split(old,*a,**k)
            tw_lean.compute=capture
            try:
                return forward()
            finally:
                tw_lean.compute=old
        from tw_capture import private_copy
        from npugraph_ex._acl_concrete_graph.acl_graph import AclGraph
        old=AclGraph.fx_run_eagerly
        @_wrap23(old)
        def run(graph,*a,**kw):
            if (self.thread==_ident23() and graph.config.get("force_eager")
                    and not kw.get("is_capturing") and not self.t.npu.is_current_stream_capturing()):
                return private_copy(graph.fx_forward,self)(*a,**kw)
            return old(graph,*a,**kw)
        AclGraph.fx_run_eagerly=run
        try:
            return forward()
        finally:
            AclGraph.fx_run_eagerly=old

    def finish(self,split):
        _need23(self.pending is None and self.pieces==(3 if split else 1)
                and self.calls==int(split) and len(self.copies)==len(self.entries),
                "first projection coverage")
        if split:
            idx=self.order[0].detach().cpu().tolist()
            _need23(len(idx)==self.n and all(idx[r["piece"]*self.sizes[0]+r["local"]]==r["row"]
                                           for r in self.entries),"index drift")
        for r,*values in self.copies:
            for field,value in zip(("input","before","after"),values):
                row=value.cpu().contiguous()
                _need23(bool(self.t.isfinite(row).all()),"nonfinite output")
                r[field]=_sha23(row.view(self.t.uint8).numpy().tobytes()).hexdigest()
        self.copies.clear()
        return self.entries


def _install23():
    if not _os23.getenv("Q38_OBSERVE"):
        return
    import torch
    from tw_capture import sha,physical
    from vllm.distributed import get_tp_group
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    old=NPUModelRunner._model_forward
    if getattr(old,"_projection23",False):
        return
    _need23(_os23.getenv("HCCL_DETERMINISTIC")=="true" and
            _os23.getenv("Q38_OBSERVE_LENGTH")=="65536","environment")
    candidate=bool(_os23.getenv("Q38_WEAVE_DIR"))
    directory=_Path23(_os23.environ["Q38_OBSERVE"]).parent/"q38_projection23"
    stream=None
    keys={}

    @_wrap23(old)
    def forward(self,*args,**kw):
        nonlocal stream
        def call():
            return old(self,*args,**kw)
        b=self.input_batch
        ids=list(b.req_ids)
        if not ids or torch.npu.is_current_stream_capturing():
            return call()
        q=self.query_start_loc.np
        starts=[int(v) for v in b.num_computed_tokens_cpu[:len(ids)]]
        if min(starts)>=LENGTH23:
            return call()
        layout=[]
        for i,rid in enumerate(ids):
            if rid not in keys:
                prompt=getattr(self.requests.get(rid),"prompt_token_ids",None)
                if prompt is None or len(prompt)!=LENGTH23:
                    return call()
                keys[rid]=digest(prompt)
            layout.append([keys[rid],starts[i],int(q[i+1]-q[i])])
        entries,n,eligible=_plan23(layout)
        if not entries:
            return call()
        group=get_tp_group()
        rank=group.rank_in_group
        if stream is None:
            _need23(group.world_size==4 and torch.npu.current_device()==rank
                    and physical(rank)==rank+2,"TP mapping")
            directory.mkdir(mode=0o700,parents=False,exist_ok=True)
            _need23(not directory.is_symlink() and not directory.stat().st_mode & 0o077,
                    "private trace")
            stream=(directory/f"rank-{rank}.jsonl").open("x",encoding="utf-8",buffering=1)
            print(_json23.dumps(dict(schema=SCHEMA23,source=sha(__file__),length=LENGTH23,
                  rank=rank,pid=_os23.getpid(),logical=rank,physical=rank+2,layer=0,
                  candidate=candidate,anchors=ANCHORS23)),file=stream)
        layers=getattr(self.model,"language_model",self.model).model.layers
        weight=layers[0].linear_attn.out_proj.weight
        _need23(len(layers)==64 and tuple(weight.shape)==(5120,1536),"first-layer GDN")
        frame=_Frame23(torch,weight.data_ptr(),entries,n,group.unique_name)
        split=candidate and eligible
        answer=frame.invoke(call,split)
        print(_json23.dumps(dict(layout=_fingerprint23(layout),rows=n,split=split,
              samples=frame.finish(split)),separators=(",",":")),file=stream)
        return answer

    forward._projection23=True
    NPUModelRunner._model_forward=forward
