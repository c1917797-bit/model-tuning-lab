"""Private probes around the original and the first repeated score invocation.

Keep one pending snapshot at a time. Never feed an observation to the model.
The two full layers use the exact slot-11 logical KV. Other layers use the last
two active pages of that slot and the first two mask rows only. Absolute
addresses, raw snapshots and page indices are never serialized.
"""

def _version28(x):
    try:
        return int(x._version)
    except RuntimeError as exc:
        # torch.inference_mode tensors may have no version counter.
        if "version counter" not in str(exc).lower():
            raise
        return None


def _describe28(t,frame,origin):
    import numpy as np
    meta,refs,data,capacity,versions=frame
    p=meta["block_size"]
    table=data["block_table"]
    pages=[row[:(n+p-1)//p].tolist() for row,n in zip(table,meta["actual_seq_lengths_kv"])]
    _check21(len(pages)==13 and all(len(set(row))==len(row) and min(row)>=0 and
             max(row)<capacity for row in pages),"invalid live page index")
    pos=data["positions"]
    _check21(pos.dtype in (t.int32,t.int64) and tuple(pos.shape) in
             ((25,),(3,25)),"active positions")
    hashes=[[digest([int(i)]) for i in row] for row in pos.reshape(-1,25).tolist()]
    start=meta["kv_start"]
    result=dict(meta=meta,reference_changes=[k for k in refs if refs[k]!=origin[k]],
                versions=versions,positions=sha256(json.dumps(hashes,separators=(",",":")).encode()).hexdigest(),
                query=_sha27(t,data["query"]),query_pair=_sha27(t,data["query"][22:24]),
                block_table=sha256(json.dumps(pages,separators=(",",":")).encode()).hexdigest(),
                target_blocks=digest(pages[11]),mask=_sha27(t,data["atten_mask"]))
    for label in ("key","value","query"):
        x=data[label]
        _check21(not np.any((x.contiguous().view(t.int16).numpy().view(np.uint16)&0x7f80)
                            ==0x7f80),"nonfinite input")
        if label!="query":
            _check21(tuple(x.shape)==(33247-start,256),"logical KV extent")
            parts=(("prefix",start,33245),("target",33245,33246),("draft",33246,33247))
            result[label]={name:_sha27(t,x[left-start:right-start]) for name,left,right in parts}
    return result


class _Read28:
    def __init__(self,t,report,layer,positions):
        self.t,self.report,self.layer,self.positions=t,report,layer,positions
        self.stream=None
        self.same=[]
        self.host=[]
        self.pre=None
        self.failed=False
        self.calls=0

    def _offload(self,frame):
        t=self.t
        meta,refs,data,capacity,versions=frame
        local={k:x.to(device="cpu",non_blocking=True) for k,x in data.items()}
        event=t.npu.Event()
        event.record()
        self.host.append((event,(meta,refs,local,capacity,versions)))

    def capture(self,kw,initial=False):
        if self.failed:
            return
        try:
            t=self.t
            stream=t.npu.current_stream()
            if initial:
                _check21(self.stream is None,"second interception")
                self.stream=stream
            self.same.append(bool(self.stream==stream))
            if self.pre is not None:
                self._offload(self.pre)
                self.pre=None
            pos=self.positions
            versions={k:_version28(kw[k]) for k in _FIELDS27}
            versions["positions"]=_version28(pos)
            frame=_snapshot28(t,kw,self.layer in (23,35))
            meta,refs,data,_=frame
            refs["positions"]=(id(pos),pos.data_ptr(),pos.storage_offset(),tuple(pos.shape),
                               tuple(pos.stride()),str(pos.dtype),str(pos.device))
            data["positions"]=pos[..., :25].detach().clone()
            sample=(*frame,versions)
            if initial:
                self.pre=sample
            else:
                self._offload(sample)
        except Exception as exc:
            self.failed=True
            _error26(self.report,"input_snapshot28",exc)

    def wrap(self,op):
        def replay(**kw):
            self.calls+=1
            if self.calls==1:
                self.capture(kw)
            result=op(**kw)
            if self.calls==1:
                self.capture(kw)
            return result
        return replay

    def finish(self,cell):
        if self.failed:
            return None
        _check21(len(self.host)==len(self.same)==3 and self.calls==7 and self.pre is None,
                 "probe count")
        for event,_ in self.host:
            event.synchronize()
        t=self.t
        layer,_,outputs,_=cell
        _check21(layer==self.layer,"probe layer")
        records=[_describe28(t,x,self.host[0][1][1]) for _,x in self.host]
        self.host.clear()
        hashes=[_sha27(t,out[22:24].cpu()) for out in outputs]
        return dict(layer=layer,slot=11,row=22,logical_kv_tokens=33247,
                    same_stream=self.same,events=3,snapshots=records,output_pairs=hashes)
