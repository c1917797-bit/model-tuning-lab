

# Q64 diagnostics only. Read the actual target-model cache after forward,
# including graph replays. No cache replacement or new device kernels.
import os as _os41
from hashlib import sha256 as _sha41
from pathlib import Path as _Path41
import json as _json41


def _need41(ok, msg):
    if not ok:
        raise ValueError("cache41 " + str(msg))


def _ids41(value):
    return [int(x) for x in value.detach().cpu().reshape(-1).tolist()]


def _prefix41(widths):
    out=[0]
    for width in widths:
        out.append(out[-1]+width)
    return out


def _logical41(rows, blocks, page):
    """Expand only the active range, not a padded or recycled cache page."""
    _need41(len(rows)==len(blocks) and page in (64,128,256,512,896), "KV inventory")
    indices=[]
    for (_,start,q),table in zip(rows,blocks):
        _need41(q>0 and start>=0 and len(table)*page>=start+q, "KV length")
        indices.extend(int(table[i//page])*page+i%page for i in range(start,start+q))
    _need41(min(indices)>=0 and len(set(indices))==len(indices), "KV mapping")
    return indices


def _kv41(m, rows, page):
    w=len(rows)
    starts=_prefix41([r[2] for r in rows])
    lengths=[p+n for _,p,n in rows]
    _need41(_ids41(m.query_start_loc[:w+1])==starts and
            _ids41(m.seq_lens[:w])==lengths, "actual query lengths")
    table=m.block_tables[:w,:(max(lengths)+page-1)//page].detach().cpu().tolist()
    slots=m.slot_mapping.reshape(-1)[:starts[-1]]
    indices=_ids41(slots)
    _need41(indices==_logical41(rows,table,page), "page to KV row")
    return slots,indices


def _index41(rows, mask, spec, plain, accepted):
    n=len(rows)
    _need41(len(mask)==n and sum(mask)==len(spec)==len(accepted)
            and len(plain)+len(spec)==n, "request map")
    seq=[]
    i=j=0
    for (_,p,q),flag in zip(rows,mask):
        if flag:
            _need41(p>=65536 and q in (1,2) and len(spec[i])>=q and
                    accepted[i] in (1,2), "speculative geometry")
            seq.append([list(spec[i][:q]),accepted[i]])
            i+=1
        else:
            _need41(p<65536 or q==1,"unbound speculative rows")
            seq.append([[plain[j]],0])
            j+=1
    flat=[z for line,_ in seq for z in line]
    _need41(min(flat)>0 and len(set(flat))==len(flat),"duplicate/null SSM slot")
    return seq


def _gdn41(m, rows):
    n=len(rows)
    mask=[False]*n
    spec,plain,accepted=[],[],[]
    if m.spec_sequence_masks is not None:
        mask=[bool(v) for v in _ids41(m.spec_sequence_masks[:n])]
        k=sum(mask)
        meta=m.spec_decode_metadata.spec_causal_conv1d
        spec=m.spec_state_indices_tensor[:k].detach().cpu().tolist()
        _need41(meta.cache_indices[:k].detach().cpu().tolist()==spec, "conv spec cache map")
        accepted=_ids41(meta.num_accepted_tokens[:k])
        _need41(_ids41(meta.query_start_loc[:k+1])==
                _prefix41([q for (_,_,q),f in zip(rows,mask) if f]),"spec offsets")
    r=n-sum(mask)
    if r:
        plain=_ids41(m.non_spec_state_indices_tensor[:r])
        _need41(_ids41(m.non_spec_query_start_loc[:r+1])==
                _prefix41([q for (_,_,q),f in zip(rows,mask) if not f]),"non-spec offsets")
        def conv_map(meta,count):
            slots=meta.cache_indices
            _need41(slots.ndim in (1,2),"plain conv metadata")
            slots=slots[:,0] if slots.ndim==2 else slots
            _need41(_ids41(slots[:count])==plain[:count] and
                    _ids41(meta.query_start_loc[:count+1])==
                    _prefix41(widths[:count]),"plain conv map or offsets")
        widths=[q for (_,_,q),f in zip(rows,mask) if not f]
        d,p=m.num_decodes,m.num_prefills
        _need41(d+p==r and widths[:d]==[1]*d,"plain decode and prefill counts")
        if d:
            conv_map(m.non_spec_decode_metadata.causal_conv1d,d)
        if p:
            conv_map(m.non_spec_prefill_metadata.causal_conv1d,r)
            _need41(_ids41(m.prefill_state_indices[:p])==plain[d:] and
                    _ids41(m.prefill_query_start_loc[:p+1])==_prefix41(widths[d:]),
                    "prefill SSM map or offsets")
    return _index41(rows,mask,spec,plain,accepted)


def _digest41(cpu):
    # The worker owns a contiguous CPU copy until the hash completes.
    return _sha41(memoryview(cpu.numpy()).cast("B")).hexdigest()


def _span41(t,cache,parts):
    # Restrict every slice before gathering. Never densify an entire paged cache.
    _need41(min(i for i,_ in parts)>=0 and
            max(i+n for i,n in parts)<=cache.shape[0],"cache range")
    pieces=[cache.narrow(0,i,n) for i,n in parts]
    return t.cat(pieces,0) if len(pieces)>1 else pieces[0]


def _runs41(ids):
    parts=[]
    for x in ids:
        if parts and x==sum(parts[-1]):
            parts[-1][1]+=1
        else:
            parts.append([x,1])
    return parts


def _disjoint41(regions):
    end=0
    prev=None
    for start,stop,label in sorted(regions):
        _need41(start>=end and stop>start, "overlapping active cache writes "+str((prev,label)))
        end=stop
        prev=label


def _ranges41(tensor,parts,label):
    # Hybrid groups can share a backing pool. A base pointer alone does not
    # name a write. Compute byte addresses only for the logically active slices.
    size=tensor.element_size()
    base=tensor.untyped_storage().data_ptr()+tensor.storage_offset()*size
    _need41(base>0 and tensor.stride(-1)==1 and tensor[0].is_contiguous(),
            "cache inner layout "+str((label,tuple(tensor.shape),tensor.stride())))
    stride=tensor.stride(0)*size
    extent=tensor[0].numel()*size
    _need41(stride>=extent,"overlapping cache stride")
    if stride != extent:
        # A hybrid page may store another state's bytes in the gap.
        return [(base+j*stride,base+j*stride+extent,label)
                for i,n in parts for j in range(i,i+n)]
    return [(base+i*stride,base+(i+n)*stride,label) for i,n in parts]


def _pages41(indices,page):
    out=[]
    for index,count in _runs41(indices):
        while count:
            block,offset=divmod(index,page)
            size=min(count,page-offset)
            out.append((block,offset,size))
            index+=size
            count-=size
    return out


def _full41(t,runner,ctx,rows,pool):
    layers=getattr(runner.model,"language_model",runner.model).model.layers
    _need41(len(layers)==64 and isinstance(ctx.attn_metadata,dict),"layer inventory")
    slots=indices=sequence=None
    seen={}
    expected=[]
    group=[]
    regions=[]
    maps={}
    bases=set()
    repeated=0
    meta_ids={}
    page=0
    def add(i,name,x):
        _need41(x.device.type=="npu" and x.device.index==t.npu.current_device(),"worker binding")
        buf=x.detach().contiguous().view(t.uint8).cpu()
        expected.append([i,name,buf.numel(),pool.submit(_digest41,buf)])
    for i,layer in enumerate(layers):
        is_kv=hasattr(layer,"self_attn")
        _need41(is_kv==(i%4==3), "attention layer order")
        block=layer.self_attn.attn if is_kv else layer.linear_attn
        key=block.layer_name if is_kv else block.prefix
        meta=ctx.attn_metadata[key]
        a,b=block.kv_cache
        for x in (a,b):
            repeated+=int(x.data_ptr() in bases)
            bases.add(x.data_ptr())
        group.append(meta_ids.setdefault(id(meta),len(meta_ids)))
        if is_kv:
            p=int(a.shape[1]*a.shape[2])
            _need41(a.dtype==b.dtype==t.bfloat16 and a.shape==b.shape and
                    a.ndim==4 and tuple(a.shape[1:]) in ((p,1,256),(1,p,256)),"BF16 KV")
            if id(meta) not in seen:
                x,y=_kv41(meta,rows,p)
                _need41(page in (0,p),"different page size")
                page=p
                maps[id(meta)]=(x,y,_pages41(y,p))
                seen[id(meta)]="kv"
            slots,indices,parts=maps[id(meta)]
            _need41(seen[id(meta)]=="kv" and p==page and max(indices)<len(a)*p,"KV capacity")
            for kind,tensor in (("k",a),("v",b)):
                view=tensor.view(len(tensor),p,256)
                _need41(view.stride()[1:]==(256,1) and view.stride(0)>=p*256,"page strides")
                start=tensor.untyped_storage().data_ptr()+tensor.storage_offset()*2
                for block_id,offset,count in parts:
                    lo=start+(block_id*view.stride(0)+offset*256)*2
                    regions.append((lo,lo+512*count,(i,kind)))
                if tensor.is_contiguous():
                    data=t.index_select(tensor.view(-1,256),0,slots)
                else:
                    data=t.cat([view[j,s:s+n] for j,s,n in parts],dim=0)
                add(i,kind,data)
        else:
            if id(meta) not in seen:
                y=_gdn41(meta,rows)
                _need41(sequence is None or [(len(z),d) for z,d in y]==
                        [(len(z),d) for z,d in sequence],"different GDN active widths or depths")
                if sequence is None:
                    sequence=y
                maps[id(meta)]=y
                seen[id(meta)]="gdn"
            logical=maps[id(meta)]
            ssm_parts=_runs41([j for line,_ in logical for j in line])
            conv_parts=_runs41([line[0] for line,_ in logical])
            widths=[2+len(line) for line,_ in logical]
            _need41(seen[id(meta)]=="gdn" and a.ndim==3 and a.shape[1]==4 and
                    a.dtype==t.bfloat16 and b.dtype==t.float32 and
                    tuple(b.shape[1:])==(12,128,128),"GDN cache ABI "+str(
                    (tuple(a.shape),str(a.dtype),tuple(b.shape),str(b.dtype))))
            regions.extend(_ranges41(b,ssm_parts,(i,"ssm")))
            for (line,_),width in zip(logical,widths):
                regions.extend(_ranges41(a[line[0]],[(0,width)],(i,"conv")))
            state=_span41(t,b,ssm_parts)
            add(i,"ssm",state)
            conv=_span41(t,a,conv_parts)
            # Width four includes the extra MTP slot only on a two-token update.
            if min(widths)==max(widths):
                active=conv[:,:widths[0]]
            else:
                active=t.cat([conv[j,:w] for j,w in enumerate(widths)],0)
            add(i,"conv",active)
    _disjoint41(regions)
    mappings=[maps[k][1] if seen[k]=="kv" else maps[k] for k in meta_ids]
    return dict(page=page,slots=_sha41(_json41.dumps(mappings).encode()).hexdigest(),
                shared_bases=repeated,active_bytes=sum(hi-lo for lo,hi,_ in regions),
                sequence=sequence,metadata_groups=group,channels=int(layers[0].linear_attn.kv_cache[0].shape[2]),
                states=[[i,k,n,f.result()] for i,k,n,f in expected])


def _install41():
    if not _os41.getenv("Q38_OBSERVE"):
        return
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import ContextVar
    from functools import wraps
    import torch
    from tw_capture import physical,sha
    from vllm.forward_context import get_forward_context
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    from vllm_ascend.compilation.acl_graph import UpdatableGraph

    old=NPUModelRunner._model_forward
    if getattr(old,"_cache41",False):
        return
    _need41(_os41.getenv("Q38_OBSERVE_LENGTH")=="65536" and
            _os41.getenv("HCCL_DETERMINISTIC")=="true","stack")
    where=_Path41(_os41.environ["Q38_OBSERVE"]).parent/"q38_cache41"
    active=ContextVar("active_target_cache41",default=None)
    original=UpdatableGraph.replay
    @wraps(original)
    def replay(graph,*a,**kw):
        ans=original(graph,*a,**kw)
        item=active.get()
        if item is not None:
            item.append(1)
        return ans
    UpdatableGraph.replay=replay
    keys={}
    stream=pool=None
    step=0

    @wraps(old)
    def forward(self,*a,**kw):
        nonlocal stream,pool,step
        b=self.input_batch
        ids=list(b.req_ids)
        if not ids or torch.npu.is_current_stream_capturing():
            return old(self,*a,**kw)
        q=self.query_start_loc.np
        rows=[]
        for i,rid in enumerate(ids):
            if rid not in keys:
                prompt=getattr(self.requests.get(rid),"prompt_token_ids",None)
                if prompt is None or len(prompt)!=65536:
                    return old(self,*a,**kw)
                keys[rid]=digest(prompt)
            rows.append([keys[rid],int(b.num_computed_tokens_cpu[i]),int(q[i+1]-q[i])])
        if stream is None:
            rank=torch.distributed.get_rank()
            _need41(0<=rank<=3 and torch.npu.current_device()==rank
                    and physical(rank)==rank+2,"device")
            where.mkdir(mode=0o700,parents=False,exist_ok=True)
            _need41(not where.is_symlink() and not where.stat().st_mode & 0o077,"trace directory")
            pool=ThreadPoolExecutor(max_workers=5,thread_name_prefix="cache41")
            stream=(where/f"rank-{rank}.jsonl").open("x",encoding="utf-8",buffering=1)
            print(_json41.dumps(dict(schema=41,source=sha(__file__),length=65536,rank=rank,
                pid=_os41.getpid(),logical=rank,physical=rank+2,
                candidate=bool(_os41.getenv("Q38_WEAVE_DIR")))),file=stream)
        ctx=get_forward_context()
        calls=[]
        tok=active.set(calls)
        try:
            answer=old(self,*a,**kw)
        finally:
            active.reset(tok)
        mode=ctx.cudagraph_runtime_mode.name
        step+=1
        data=_full41(torch,self,ctx,rows,pool)
        layout=_sha41(_json41.dumps(rows,separators=(",",":")).encode()).hexdigest()
        print(_json41.dumps(dict(step=step,layout=layout,mode=mode,replay=len(calls),
              **data),separators=(",",":")),file=stream)
        return answer
    forward._cache41=True
    NPUModelRunner._model_forward=forward


_previous41=globals().get("register")
def register():
    _previous41()
    _install41()
