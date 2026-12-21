"""Private repeat26 extension. Scope is one native layer on step 823.

Snapshots bracket the six full FIA calls. The initial snapshots stay on device
until the original FIA invocation has returned. No output or state replacement.
Only the logical KV for slot 11 is read. Do not export the raw trace directory.
"""
import math as _math27
from numbers import Integral as _Int27, Real as _Real27

_FIELDS27=("query","key","value","block_table","atten_mask")


def _logical27(t,x,index,page):
    # The backend can fold the singleton KV head into the last dimension.
    # Do not interpret non-TND/NZ or padded channels as ordinary KV.
    _check21(x.dtype==t.bfloat16 and len(x)>0 and tuple(x.shape[1:]) in
             ((page,256),(page,1,256),(1,page,256)), "unsupported KV view")
    blocks=x.detach().view(len(x),page,256)
    # Index a private, bounded copy. The unsanitized page IDs are validated
    # after forward. Out-of-range IDs invalidate the observation, never clip
    # the block table consumed by the model.
    selected=blocks.index_select(0,index.clamp(0,len(x)-1))
    return selected.reshape(-1,256)[:33247]


def _snapshot27(t,kw):
    q,b,m=kw["query"],kw["block_table"],kw["atten_mask"]
    integer_keys=("num_key_value_heads","num_heads","block_size","sparse_mode")
    _check21(all(isinstance(kw[k],_Int27) for k in integer_keys)
             and isinstance(kw["scale"],_Real27),"host scalars")
    meta={k:int(kw[k]) for k in integer_keys}
    meta.update(scale=float(kw["scale"]),input_layout=kw["input_layout"])
    p=meta["block_size"]
    for key in ("actual_seq_lengths","actual_seq_lengths_kv"):
        values=kw[key]
        _check21(isinstance(values,(list,tuple)) and
                 all(isinstance(v,_Int27) for v in values),"host lengths")
        meta[key]=list(map(int,values))
    lengths=meta["actual_seq_lengths_kv"]
    _check21(type(p) is int and p in (64,128,256,512) and
             kw["input_layout"]=="TND" and kw["sparse_mode"]==3 and
             kw["num_heads"]==6 and kw["num_key_value_heads"]==1 and
             _math27.isfinite(meta["scale"]) and
             meta["actual_seq_lengths"]==list(range(2,25,2))+[25] and
             len(lengths)==13 and lengths[11]==33247 and
             min(lengths)>=32768 and max(lengths)<=33280,"FIA layout")
    _check21(tuple(q.shape)==(25,6,256) and q.dtype==t.bfloat16 and
             b.dtype in (t.int32,t.int64) and b.ndim==2 and len(b)>=13 and
             (max(lengths)+p-1)//p<=b.shape[1]<=8192 and
             m.ndim==2 and m.dtype in (t.bool,t.uint8,t.int8) and
             tuple(m.shape)==(2048,2048) and
             all(kw[k].device==q.device for k in _FIELDS27),"device ABI")
    # Keep one full input frame in device memory. Never gather another slot.
    table=b[:13].detach().clone()
    ids=table[11,:(33247+p-1)//p].to(dtype=t.int64)
    data=dict(block_table=table,query=q.detach().clone(),
              key=_logical27(t,kw["key"],ids,p),
              value=_logical27(t,kw["value"],ids,p),atten_mask=m.detach().clone())
    refs={k:(id(kw[k]),kw[k].data_ptr(),kw[k].storage_offset(),tuple(kw[k].shape),
             tuple(kw[k].stride()),str(kw[k].dtype),str(kw[k].device)) for k in _FIELDS27}
    return meta,refs,data,min(len(kw["key"]),len(kw["value"]))


def _sha27(t,x):
    return _digest22(x.contiguous().reshape(-1),t)["sha256"]


def _describe27(t,capture,origin):
    import numpy as np
    meta,refs,data,capacity=capture
    p=meta["block_size"]
    table=data["block_table"]
    pages=[row[:(n+p-1)//p].tolist() for row,n in zip(table,meta["actual_seq_lengths_kv"])]
    _check21(len(pages)==13 and all(len(set(row))==len(row) and min(row)>=0 and
             max(row)<capacity for row in pages),"invalid live page index")
    result=dict(meta=meta,reference_changes=[k for k in _FIELDS27 if refs[k]!=origin[k]],
                query=_sha27(t,data["query"]),query_pair=_sha27(t,data["query"][22:24]),
                block_table=sha256(json.dumps(pages,separators=(",",":")).encode()).hexdigest(),
                target_blocks=digest(pages[11]),mask=_sha27(t,data["atten_mask"]))
    for label in ("key","value","query"):
        x=data[label]
        _check21(not np.any((x.contiguous().view(t.int16).numpy().view(np.uint16)&0x7f80)
                            ==0x7f80),"nonfinite input")
        if label!="query":
            result[label]={name:_sha27(t,x[left:right]) for name,left,right in (
                ("prompt",0,32768),("decode",32768,33245),("target",33245,33246),
                ("draft",33246,33247))}
    return result


def _dense27(t,data,scale):
    """Causal sliding-window-free TND, six query heads to one KV head.

    FP64 is diagnostic only. It never sets a tolerance or selects a result.
    """
    import numpy as np
    if scale!=0.0625 or not np.array_equal(data["atten_mask"].numpy(),
                                           np.triu(np.ones((2048,2048),dtype=np.int8),1)):
        return None
    def double(x):
        return x.float().numpy().astype(np.float64)
    q=double(data["query"][22:24])
    k=double(data["key"])
    scores=np.einsum("rhd,td->rht",q,k,optimize=False)*scale
    del k
    scores[0,:,-1]=-np.inf
    weights=np.exp(scores-scores.max(axis=-1,keepdims=True))
    weights/=weights.sum(axis=-1,keepdims=True)
    ref=np.einsum("rht,td->rhd",weights,double(data["value"]),optimize=False)
    _check21(bool(np.isfinite(ref).all()),"nonfinite reference")
    return ref


def _error27(ref,x):
    import numpy as np
    err=x.float().numpy().astype(np.float64)-ref
    return dict(max_abs=np.max(np.abs(err),axis=-1).tolist(),
                rmse=np.sqrt(np.mean(err*err,axis=-1)).tolist())


class _Read27:
    def __init__(self,t,report):
        self.t,self.report=t,report
        self.stream=None
        self.events=[]
        self.host=[]
        self.pre=None
        self.failed=False
        self.calls=0

    def _offload(self,frame):
        t=self.t
        meta,refs,data,capacity=frame
        local={k:x.to(device="cpu",non_blocking=True) for k,x in data.items()}
        event=t.npu.Event()
        event.record()
        self.events.append(event)
        self.host.append((meta,refs,local,capacity))

    def capture(self,kw,initial=False):
        if self.failed:
            return
        try:
            t=self.t
            stream=t.npu.current_stream()
            if initial:
                _check21(self.stream is None,"second interception")
                self.stream=stream
                self.same=[]
            self.same.append(bool(self.stream==stream))
            if self.pre is not None:
                self._offload(self.pre)
                self.pre=None
            frame=_snapshot27(t,kw)
            if initial:
                self.pre=frame
            else:
                self._offload(frame)
        except Exception as exc:
            self.failed=True
            _error26(self.report,"input_snapshot",exc)

    def wrap(self,op):
        def replay(**kw):
            self.calls+=1
            if self.calls<=5:
                self.capture(kw)
            result=op(**kw)
            if self.calls==5:
                self.capture(kw)
            return result
        return replay

    def finish(self,cells):
        if self.failed:
            return
        _check21(len(self.events)==len(self.host)==len(self.same)==7 and
                 self.calls==7 and self.pre is None,"probe count")
        for event in self.events:
            event.synchronize()
        t=self.t
        (_,_,outputs,isolated),=[x for x in cells if x[0]==19]
        records=[_describe27(t,x,self.host[0][1]) for x in self.host]
        same_data=all(all(obs[k]==records[0][k] for k in
            ("query","key","value","mask","meta","target_blocks","block_table"))
            for obs in records)
        ref=None
        if same_data:
            ref=_dense27(t,self.host[0][2],records[0]["meta"]["scale"])
        hashes=[_sha27(t,out[22:24].cpu()) for out in outputs]
        self.report["fia27"]=dict(layer=19,slot=11,row=22,logical_kv_tokens=33247,
             same_stream=self.same,events=len(self.events),snapshots=records,
             output_pairs=hashes,reference=None if ref is None else dict(
                full=[_error27(ref,x[22:24].cpu()) for x in outputs],
                single=[_error27(ref,x.cpu()) for x in isolated]))
        self.host.clear()
