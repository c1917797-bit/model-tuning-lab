"""One-frame FIA-v1 shadow ABBA. No model output, sampling or cache update is replaced."""
import json
from pathlib import Path
import sys
import workspace29 as parent
import split29 as split
from split29 import check, digest

PIN = "17bc20aaccd3d99abcd550830008b43e10aee389e8525c943a2e9b673074eee6"
STARTS = [33228,33232,33236,33242,33246,33250,33254,33260,33258,33260,33268,33272,33278]
LENGTHS = [v + (2 if i < 12 else 1) for i, v in enumerate(STARTS)]
NAMES = ["native", "A1", "B1", "B2", "A2"]
LAYERS = [3,7,43]
FIELDS = ["query", "key", "value", "block_table", "atten_mask"]
MIB = 1024**2
# Space for 3380 page pairs, private scratch, small tiles and a device reserve.
REQUIRED = 3380*65536*2 + (256+96+384)*MIB

LIVE = r'''
def _versions30(kw):
    observed={}
    for name in _FIELDS30:
        try:
            observed[name]=int(kw[name]._version)
        except (RuntimeError,AttributeError,KeyError):
            # Inference tensors can lack a version counter. Missing is not zero.
            observed[name]=None
    return observed


def _ensure30(ok, why):
    if not ok:
        raise ValueError("interleave30 "+why)


def _mapping30(rows, lengths, capacity):
    # Only page indices are host-side metadata. Preserve shared prefix aliases.
    valid = {}
    refs = []
    _ensure30(len(rows)==len(lengths), "table length")
    for row,n in zip(rows,lengths):
        pages=(n+127)//128
        ids=row[:pages]
        _ensure30(n>0 and len(ids)==len(set(ids))==pages and
                  min(ids)>=0 and max(ids)<capacity, "active page")
        refs.append(ids)
        for i,p in enumerate(ids):
            valid[p]=max(valid.get(p,0),min(n-128*i,128))
    ordered=sorted(valid)
    dense={p:i for i,p in enumerate(ordered)}
    remap=[[dense[p] for p in row]+[0]*(len(rows[0])-len(row)) for row in refs]
    return ordered,[valid[p] for p in ordered],remap


def _swap_plan30(n):
    # Permutation src[2*i+j] -> dst[j*n+i] is a product of two reflections
    # per cycle. Each reflection is disjoint swaps and uses bounded tiles.
    seen=set()
    steps=[[],[]]
    for start in range(2*n):
        if start in seen:
            continue
        cycle=[]
        i=start
        while i not in seen:
            cycle.append(i)
            seen.add(i)
            i=(i%2)*n+i//2
        _ensure30(i==start,"mapping")
        for r in (0,1):
            for j,left in enumerate(cycle):
                right=cycle[(r-j)%len(cycle)]
                if left<right:
                    steps[r].append((left,right))
    return steps


def _permute30(t,flat,steps):
    for swaps in steps:
        for i in range(0,len(swaps),32):
            # No index can be both a source and destination of distinct swaps.
            idx=[v for pair in swaps[i:i+32] for v in pair]
            src=t.tensor(idx,device=flat.device,dtype=t.int64)
            dst=t.tensor([idx[j^1] for j in range(len(idx))],device=flat.device,dtype=t.int64)
            tile=flat.index_select(0,src)
            flat.index_copy_(0,dst,tile)


def _check_data30(t,k,v,ids,tails,flat,layout,initial=False):
    # The source views can be noncontiguous. Do not select or flatten full
    # model storage. Copy runs of at most 32 consecutive active page pairs.
    n=len(ids)
    ok=[]
    i=0
    while i<n:
        j=i+1
        while j<min(i+32,n) and ids[j]==ids[j-1]+1:
            j+=1
        lo,hi=ids[i],ids[j-1]+1
        # Always materialize a fresh small tensor before clearing inactive
        # tail rows, including one-page runs for which contiguous() can alias.
        pair=t.stack((k[lo:hi],v[lo:hi]),dim=1)
        for z in range(i,j):
            if tails[z]<128:
                pair[z-i,:,tails[z]:].zero_()
        if initial:
            flat[2*i:2*j].copy_(pair.view(-1,128,256))
        if layout=="A":
            other=flat[2*i:2*j].view(j-i,2,128,256)
        else:
            other=t.stack((flat[i:j],flat[n+i:n+j]),dim=1)
        ok.append((pair.view(t.int16)==other.view(t.int16)).all())
        if initial:
            ok.append(t.isfinite(pair).all())
        i=j
    _ensure30(bool(t.stack(ok).all().item()),"effective KV changed")


def _delta30(t,a,b):
    # Only mismatch counts, including signed-zero bit differences, leave the device.
    counts=(a.contiguous().view(t.int16)!=b.contiguous().view(t.int16)).to(t.int32)
    per=counts.sum(dim=-1,dtype=t.int32).cpu().tolist()
    return dict(total=sum(map(sum,per)),per_head=per,
                row22=sum(per[22]),row23=sum(per[23]))


def _one30(t,tn,kw,live,stream):
    ws=tn._npu_fused_infer_attention_score_get_max_workspace(**kw)
    size=ws.numel()*ws.element_size()
    q=kw["query"]
    _ensure30(0<size<=256*1024**2 and ws.is_contiguous() and ws.device==q.device,"scratch")
    out=t.empty(q.shape,device=q.device,dtype=q.dtype)
    lse=t.empty(1,device=q.device,dtype=q.dtype)
    ptr=lambda x:x.untyped_storage().data_ptr()
    buffers={ptr(x) for x in (ws,out,lse)}
    _ensure30(len(buffers)==3 and 0 not in buffers and not buffers.intersection(
              ptr(x) for x in live+[kw[name] for name in ("key","value","query","block_table","atten_mask")]),
              "scratch alias")
    ws.zero_()
    out.zero_()
    lse.zero_()
    addr=out.data_ptr()
    result=tn.npu_fused_infer_attention_score.out(**kw,workspace=ws,out=[out,lse])
    _ensure30(result[0].data_ptr()==out.data_ptr()==addr and result[0].shape==q.shape and
              out.dtype==q.dtype and t.npu.current_stream()==stream,"out binding")
    return out,size


def _budget30(t,tn,entry):
    api=t.npu
    memory=getattr(api,"mem_get_info",None) or getattr(tn.npu,"mem_get_info",None)
    _ensure30(callable(memory),"memory API unavailable")
    device=api.current_device()
    free,total=map(int,memory(device))
    reserved=int(api.memory_reserved(device))
    allocated=int(api.memory_allocated(device))
    stats=api.memory_stats(device)
    active=max(allocated,int(stats.get("active_bytes.all.current",allocated)))
    cached=max(0,reserved-active)
    split=stats.get("inactive_split_bytes.all.current")
    whole=0 if split is None else max(0,cached-int(split))
    largest=None
    snapshot=getattr(api,"memory_snapshot",None)
    if callable(snapshot):
        try:
            segments=[s for s in snapshot() if s.get("device")==device]
            blocks=[int(b["size"]) for s in segments for b in s["blocks"] if b["state"]=="inactive"]
            if segments:
                largest=max(blocks,default=0)
                # Fully inactive segments may be returned by the allocator.
                release=sum(int(s["total_size"]) for s in segments if s["blocks"]
                            and all(b["state"]=="inactive" for b in s["blocks"]))
                whole=min(cached,release,whole if split is not None else release)
        except Exception:
            pass
    entry.update(free=free,total_memory=total,required=_REQUIRED30,
                 reserved=reserved,allocated=allocated,cached=cached,active=active,
                 inactive_split=split,whole=whole,largest_inactive=largest)
    _ensure30(total>=reserved>=allocated>=0 and 0<=free<=total and
              free+whole>=_REQUIRED30,"insufficient free memory")


def _shadow30(t,tn,kw,y,entry):
    q,k,v,b,m=(kw[x] for x in ("query","key","value","block_table","atten_mask"))
    stream=t.npu.current_stream()
    _ensure30(set(kw)==set(("query","key","value","num_key_value_heads","num_heads","scale",
                          "atten_mask","block_table","input_layout","block_size",
                          "actual_seq_lengths","actual_seq_lengths_kv","sparse_mode"))
              and (kw["input_layout"],kw["sparse_mode"],kw["num_heads"],kw["num_key_value_heads"],
                   kw["block_size"],kw["scale"])==("TND",3,6,1,128,0.0625)
              and list(kw["actual_seq_lengths"])==_QLENS29 and list(kw["actual_seq_lengths_kv"])==_KV30
              and tuple(q.shape)==tuple(y.shape)==(25,6,256)
              and q.dtype==k.dtype==v.dtype==y.dtype==t.bfloat16 and k.shape==v.shape
              and tuple(k.shape[1:]) in ((128,256),(1,128,256),(128,1,256))
              and b.ndim==2 and len(b)>=13 and 260<=b.shape[1]<=8192
              and b.dtype in (t.int32,t.int64) and tuple(m.shape)==(2048,2048)
              and m.dtype in (t.int8,t.uint8,t.bool) and all(x.device==q.device for x in (k,v,b,m,y)),
              "geometry")
    ks,vs=(x.view(len(x),128,256) for x in (k,v))
    _ensure30(ks.stride()==vs.stride()==(65536,256,1)
              and vs.data_ptr()-ks.data_ptr()==32768*k.element_size(),"source layout")
    _budget30(t,tn,entry)
    # Keep Q, K, V, mask and every score on device. Page IDs are used only
    # to build a compact metadata table and never written to the report.
    ids,tails,dense=_mapping30(b[:13,:260].detach().cpu().tolist(),_KV30,len(k))
    n=len(ids)
    _ensure30(260<=n<=3380,"capacity")
    table=t.zeros((13,b.shape[1]),device=q.device,dtype=b.dtype)
    table[:,:260].copy_(t.tensor(dense,device=q.device,dtype=b.dtype))
    query=q.detach().clone()
    mask=m.detach().clone()
    original=y.detach().clone()
    flat=t.empty((2*n,128,256),device=q.device,dtype=k.dtype)
    plan=_swap_plan30(n)
    data=dict(kw,query=query,block_table=table,atten_mask=mask,
              actual_seq_lengths=list(_QLENS29),actual_seq_lengths_kv=list(_KV30))
    scores=[original]
    sizes=[]
    strides=[]
    for i,layout in enumerate("ABBA"):
        if i==1:
            _permute30(t,flat,plan)
        if i==3:
            _permute30(t,flat,plan[::-1])
        _check_data30(t,ks,vs,ids,tails,flat,layout,i==0)
        x,z=(flat[::2],flat[1::2]) if layout=="A" else (flat[:n],flat[n:])
        size=(n,)+tuple(k.shape[1:])
        data.update(key=x.view(size),value=z.view(size))
        stride=65536 if layout=="A" else 32768
        _ensure30(x.stride()==z.stride()==(stride,256,1) and
                  data["key"].stride(0)==data["value"].stride(0)==stride,"shadow layout")
        _ensure30(bool((query.contiguous().view(t.int16)==q.contiguous().view(t.int16)).all().item())
                  and bool((mask==m).all().item()) and
                  table[:,:260].cpu().tolist()==dense,"shadow metadata")
        # Within this layer only. Repacking the private buffer between calls
        # deliberately changes its version, so compare only across each call.
        pair=dict(arm=_NAMES30[i+1],before=_versions30(data))
        entry["private_versions"].append(pair)
        entry["live_versions"].append(_versions30(kw))
        out,scratch=_one30(t,tn,data,[q,k,v,b,m,y]+scores,stream)
        entry["live_versions"].append(_versions30(kw))
        pair["after"]=_versions30(data)
        scores.append(out)
        sizes.append(scratch)
        strides.append(stride)
    _ensure30(all(bool(t.isfinite(x).all().item()) for x in scores) and
              _delta30(t,y,original)["total"]==0 and t.npu.current_stream()==stream,
              "native output changed or nonfinite")
    diffs={a+"_"+_NAMES30[j]:_delta30(t,scores[i],scores[j])
           for i,a in enumerate(_NAMES30) for j in range(i+1,5)}
    entry.update(complete=True,unique_pages=n,aliases=3380-n,used_rows=sum(tails),
                 bytes=flat.numel()*flat.element_size(),strides=strides,workspace=sizes,
                 original_preserved=True,diffs=diffs)


def _out_ws29(t,tn,kw,layer,record):
    # The ordinary call is unconditional and its return object is untouched.
    before=_versions30(kw)
    result=tn.npu_fused_infer_attention_score(**kw)
    entry=dict(layer=layer,complete=False,live_versions=[before,_versions30(kw)],private_versions=[])
    record["calls"].append(entry)
    try:
        _shadow30(t,tn,kw,result[0],entry)
    except Exception as exc:
        entry["error"]=str(exc) if str(exc).startswith("interleave30 ") else type(exc).__name__
    entry["live_versions"].append(_versions30(kw))
    return result
'''



def render(obs):
    check(digest(Path(parent.__file__)) == PIN, "workspace source changed")
    body = parent.render(obs)
    original = body[body.index(b"def _out_ws29("):body.index(b"def _bind_ws29(")]
    entry = (f"\n_STARTS30={STARTS!r}\n_KV30={LENGTHS!r}\n_NAMES30={NAMES!r}\n"
             f"_REQUIRED30={REQUIRED!r}\n_FIELDS30={FIELDS!r}\n")
    body = body.replace(original, entry.encode()+LIVE.encode()+b"\n")
    patches = [
        ("    @wraps(old)\n    def forward(self,*args,**kw):\n        global _record_ws29",
         """    from tw_capture import physical
    sample=NPUModelRunner._sample
    cells=dict(zip(sample.__code__.co_freevars,sample.__closure__ or ()))
    _check21("serial" in cells and "known" in cells and getattr(sample,"_tw_observed",False),
             "interleave30 sampler")
    @wraps(old)
    def forward(self,*args,**kw):
        global _record_ws29
        if cells["serial"].cell_contents!=823 or torch.distributed.get_rank()!=3:
            return old(self,*args,**kw)
        if torch.npu.current_device()!=3 or physical(3)!=5:
            return old(self,*args,**kw)"""),
        ("if starts is None or torch.npu.is_current_stream_capturing():",
         """if (starts!=_STARTS30 or torch.npu.is_current_stream_capturing()
                or cells["known"].cell_contents.get(self.input_batch.req_ids[11])!=_PROMPT26):"""),
        ("# Restrict the copies to the sixteen main-model attention instances.",
         "# Only the three witnessed main-model layers on physical 5."),
        ("for i in range(3,64,4):\n                impl=",
         "for i in (3,7,43):\n                impl="),
        ('len(record["calls"])==16,"incomplete workspace forward"',
         'len(record["calls"])==3,"incomplete interleave forward"'),
    ]
    for before, after in patches:
        check(body.count(before.encode()) == 1, "interleave30 render anchor")
        body = body.replace(before.encode(), after.encode())
    compile(body, "<tw_observe.interleave30>", "exec")
    return body


def version_summary(entry):
    live,private=entry["live_versions"],entry["private_versions"]
    check(len(live)==11 and [p["arm"] for p in private]==NAMES[1:],"version coverage")
    all_samples=live+[p[k] for p in private for k in ("before","after")]
    check(all(set(v)==set(FIELDS) and all(j is None or type(j) is int and j>=0
              for j in v.values()) for v in all_samples),"invalid version counter")
    def changes(before,after):
        return [k for k in FIELDS if before[k]!=after[k]]
    live_changes=[changes(a,b) for a,b in zip(live,live[1:])]
    private_changes={p["arm"]:changes(p["before"],p["after"]) for p in private}
    return dict(all_readable=all(None not in v.values() for v in all_samples),
                live_changes=live_changes,private_changes=private_changes,
                changed=any(live_changes) or any(private_changes.values()))


def validate_entry(entry):
    if not entry["complete"]:
        check(entry["complete"] is False and entry.get("error"), "unexplained incomplete probe")
        return False
    n=entry["unique_pages"]
    version_summary(entry)
    check(entry["complete"] is True and "error" not in entry and entry["original_preserved"] is True
          and 260<=n<=3380 and entry["aliases"]==3380-n and entry["bytes"]==n*65536*2
          and max(LENGTHS)<=entry["used_rows"]<=min(sum(LENGTHS),128*n)
          and entry["strides"]==[65536,32768,32768,65536] and len(entry["workspace"])==4
          and all(type(z) is int and 0<z<=256*MIB for z in entry["workspace"]),
          "invalid shadow receipt")
    check(entry["required"]==REQUIRED and entry["total_memory"]>=entry["reserved"]>=entry["allocated"]>=0
          and entry["active"]>=entry["allocated"] and entry["cached"]==entry["reserved"]-entry["active"]
          and 0<=entry["whole"]<=entry["cached"] and entry["free"]+entry["whole"]>=REQUIRED
          and (entry["inactive_split"] is None or
               entry["whole"]<=max(0,entry["cached"]-entry["inactive_split"])), "memory gate")
    diffs=entry["diffs"]
    check(set(diffs)=={a+"_"+b for i,a in enumerate(NAMES) for b in NAMES[i+1:]},
          "missing shadow comparison")
    for d in diffs.values():
        per=d["per_head"]
        check(len(per)==25 and all(len(row)==6 and all(type(z) is int and 0<=z<=256 for z in row)
              for row in per) and d["total"]==sum(map(sum,per))
              and d["row22"]==sum(per[22]) and d["row23"]==sum(per[23]), "shadow counts")
    return True


def extract(ctx,owner,arm,rows):
    root=owner/("Aobs" if ctx.arm=="A" else "Bobs")/"q38_observe"
    check(len(rows)==512 and rows[505]["position"]==506 and rows[505]["step"]==824
          and (rows[505]["slot"],rows[505]["flat"])==(11,22)
          and parent.d.OBS.fc.KEYS[22]=="request-20"
          and ctx.prompt==parent.d.OBS.token_hash(ctx.prompts[22]), "interleave focus")
    pins=[]
    record=None
    for rank in range(4):
        path=root/f"sample-{rank}.jsonl"
        raw=path.read_bytes()
        pin=arm["summary"]["trace_sha256"][path.name]
        check(parent.w.sha(raw)==pin, "shadow sampler drift")
        pins.append(pin)
        head,*frames=[json.loads(line) for line in raw.splitlines()]
        check(head["rank"]==head["logical"]==rank and head["physical"]==rank+2
              and head["source"]==ctx.rendered["tw_observe.py"] and len(frames)>=824,
              "shadow rank or source")
        for i,x in enumerate(frames,1):
            check((x["step"],x["rank"])==(i,rank),"shadow step")
            if i==824:
                check([r[1] for r in x["rows"]]==STARTS and x["rows"][11][0]==ctx.prompt
                      and [r[2:] for r in x["rows"]]==[[2,1]]*12+[[1,0]],"shadow positions")
            if i==824 and rank==3:
                record=x["workspace29"]
            else:
                check(x["workspace29"] is None,"shadow escaped scope")
    check(record is not None and record["layout"]=="TND" and record["page"]==128
          and record["q"]==parent.QLENS and record["kv"]==LENGTHS and record["mode"]=="NONE"
          and record["capturing"] is False and record["draft"] is False
          and [c["layer"] for c in record["calls"]]==LAYERS,"shadow binding")
    complete=all([validate_entry(c) for c in record["calls"]])
    for c in record["calls"]:
        if c["complete"]:
            c["versions"]=version_summary(c)
    exact=complete and all(not c["versions"]["changed"] and
                           all(d["total"]==0 for d in c["diffs"].values()) for c in record["calls"])
    return dict(complete=complete,exact=exact,step=824,physical=5,logical=3,
                order=NAMES,trace_hashes=pins,calls=record["calls"],timing_credit=False,
                live_version_order=[name+suffix for name in NAMES for suffix in ("_before","_after")]
                                   +["layer_exit"],
                all_versions_readable=complete and all(c["versions"]["all_readable"]
                                                       for c in record["calls"]),
                kernel_entry_proven=False,formal=False)


def checked(job,owner):
    result=split.audit(job,owner)
    result["reference_exact"]=result["ordered_exact"]
    result["ordered_exact"]=bool(result["reference_exact"] and result["extra"]["probe"]["exact"])
    return result


if __name__=="__main__":
    split.private(split.main,audit=checked)(sys.modules[__name__])
