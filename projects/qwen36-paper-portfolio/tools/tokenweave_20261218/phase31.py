"""Diagnostic only. Split one ordered Q32 MTP1 step at its final slot.

On each selected layer two real TND scores produce all 25 rows. No full-batch
answer, golden tensor, resampling, KV mutation or cross-rank exchange.
Both arms of an optional comparison use the split. R and R2 remain the
unchanged native references in split29.audit.
"""
import json
from hashlib import sha256
from pathlib import Path
import sys

import batch31 as batch
import guarded30 as guard
from batch31 import check,digest,w,private,split,live,kv,pair,LAYERS

PINS={batch:"e1c49d9222283a6c20f46001d0ff1ddcf99ad94599d85d7122b5f7dcbb036a57",
      guard:"f58f34d0a7e15558119f09896bd3535796f87512e119579f9cc9b1afd4b22bbe"}
CUTS=(("verify",0,12,0,24),("decode",12,13,24,25))
SCALARS=dict(num_heads=6,num_key_value_heads=1,block_size=128,input_layout="TND",
             sparse_mode=3,scale=0.0625)

HOOK=r'''        def fia(*args,**kwargs):
            if _thread26()!=thread or t.npu.is_current_stream_capturing():
                return op(*args,**kwargs)
            # The pinned parent installs this only at step 824 in eager mode
            # with the original 13 owners, lengths, token positions and drafts.
            if not _phase_match31(kwargs):
                report["errors"].append("phase31 unsupported batch")
                return op(*args,**kwargs)
            _check21(not args and len(cells)<16 and layer==3+4*len(cells)
                     and self._layer_name=="language_model.model.layers.%d.self_attn.attn"%layer,
                     "phase31 layer order")
            used,stamp=_guardcopy30(t,kwargs)
            entered=_enter31(t,used,layer)
            result,phase=_phase_score31(t,op,used,entered)
            # Derive the witness from the actual concatenated output. No
            # fallback to a third score, even if a subcall or its audit fails.
            cell=_exit31(t,used,result,layer,entered)
            post=_enter31(t,used,layer)
            phase["post_inputs"]=_phase_inputs31(post[0]["batch31"])
            phase["post_versions"]=post[0]["batch31"]["versions"]
            phase["post_bound"]=post[1:]==entered[1:]
            cell[1]["guard"]=dict(before=stamp,after=_guardstamp30(t,kwargs,used))
            cell[1]["phase31"]=phase
            cells.append(cell)
            return result
'''

LIVE=r'''
def _phase_match31(kw):
    a,b=kw.get("actual_seq_lengths"),kw.get("actual_seq_lengths_kv")
    return (isinstance(a,(list,tuple)) and isinstance(b,(list,tuple))
            and list(a)==list(range(2,25,2))+[25] and list(b)==_KV29
            and "query" in kw and tuple(kw["query"].shape)==(25,6,256))


def _phase_inputs31(b):
    # Commit to every active KV row via the same partitioned digests that
    # batch31 verifies. The table commitment covers exactly 260 active pages.
    import json
    slots=[{k:v for k,v in x.items() if k!="score"} for x in b["slots"]]
    return [sha256(json.dumps(s,sort_keys=True).encode()).hexdigest() for s in slots]


def _phase_meta31(t,src,sub,cut):
    kind,lo,hi,start,end=cut
    q=src["query"]
    table=src["block_table"]
    lengths=list(src["actual_seq_lengths"])
    shift=lengths[lo-1] if lo else 0
    _check21(shift==start and lengths[hi-1]==end and set(src)==set(sub)
             and all(src[k] is sub[k] for k in src if k not in
                     ("query","block_table","actual_seq_lengths","actual_seq_lengths_kv"))
             and [v-shift for v in lengths[lo:hi]]==sub["actual_seq_lengths"]
             and _KV29[lo:hi]==sub["actual_seq_lengths_kv"],"phase31 metadata")
    _check21(260<=table.shape[1]<=8192 and table.dtype==t.int32
             and sub["block_table"].is_contiguous(),"phase31 page ABI")
    parts={}
    for k,i,n in (("query",start,end-start),("block_table",lo,hi-lo)):
        base,x=src[k],sub[k]
        offset=i*base.stride(0)
        _check21(tuple(x.shape)==(n,*base.shape[1:]) and x.stride()==base.stride()
                 and x.dtype==base.dtype and x.device==base.device
                 and x.untyped_storage().data_ptr()==base.untyped_storage().data_ptr()
                 and x.storage_offset()-base.storage_offset()==offset
                 and x.data_ptr()==base.data_ptr()+offset*base.element_size(),"phase31 subview")
        parts[k]=dict(shape=list(x.shape),stride=list(x.stride()),
                      offset=offset,dtype=str(x.dtype),source_view=True)
    pages=sub["block_table"][:,:260].detach().cpu().contiguous()
    return dict(kind=kind,slots=[lo,hi],rows=[start,end],views=parts,
                queries=_pair29(t,sub["query"].detach()),
                tables=[sha256(z.numpy()).hexdigest() for z in pages],
                q_lengths=list(sub["actual_seq_lengths"]),
                kv_lengths=list(sub["actual_seq_lengths_kv"]),
                scalars={k:sub[k] for k in _SCALARS_PHASE31},
                same_kv_mask=True)


def _phase_score31(t,op,kw,entered):
    original,stream,binding=entered
    b=original["batch31"]
    versions=_versions31(kw)
    _check21(_phase_match31(kw) and set(kw)==set(_FIELDS31)|set(_SCALARS_PHASE31)|
             {"actual_seq_lengths","actual_seq_lengths_kv"} and
             all(kw[k]==v for k,v in _SCALARS_PHASE31.items()) and original["triangular"]
             and all(type(v) is int and v>=0 for v in versions)
             and b["versions"]==[versions,versions],"phase31 original ABI")
    def watch(sub):
        _check21(t.npu.current_stream()==stream and not t.npu.is_current_stream_capturing()
                 and _binding31(t,kw)==binding and _versions31(kw)==versions
                 and _versions31(sub)==versions and _phase_match31(kw),"phase31 live binding")
        return _versions31(sub)
    parts=[]
    receipts=[]
    aux=[]
    for cut in _CUTS_PHASE31:
        kind,lo,hi,start,end=cut
        # Q lengths are cumulative within each TND subcall. PA lengths are
        # absolute per sequence and remain unchanged. No KV slicing.
        with t.inference_mode(False),t.no_grad():
            sub=dict(kw,query=kw["query"][start:end],block_table=kw["block_table"][lo:hi],
                     actual_seq_lengths=[x-start for x in kw["actual_seq_lengths"][lo:hi]],
                     actual_seq_lengths_kv=list(kw["actual_seq_lengths_kv"][lo:hi]))
        child_binding=_binding31(t,sub)
        item=_phase_meta31(t,kw,sub,cut)
        lines=b["slots"][lo:hi]
        _check21(item["tables"]==[s["table"] for s in lines] and
                 item["queries"]==[row for s in lines for row in s["query"]],"phase31 child bytes")
        before=watch(sub)
        answer=op(**sub)
        after=watch(sub)
        _check21(isinstance(answer,(tuple,list)) and len(answer)==2 and
                 child_binding==_binding31(t,sub) and item==_phase_meta31(t,kw,sub,cut),
                 "phase31 child binding")
        y,lse=answer
        _check21(y.shape==sub["query"].shape and y.dtype==t.bfloat16 and y.device==kw["query"].device
                 and (lse is None or t.is_tensor(lse) and lse.numel()<=1),
                 "phase31 output or active LSE")
        item.update(versions=[before,after],same_stream=True,score=_pair29(t,y.detach()),
                    shape=list(y.shape),dtype=str(y.dtype),lse=None if lse is None else list(lse.shape))
        parts.append(y)
        aux.append(lse)
        receipts.append(item)
    y=t.cat(parts,dim=0)
    rows=_pair29(t,y.detach())
    _check21(rows==[z for item in receipts for z in item["score"]] and
             tuple(y.shape)==(25,6,256) and _versions31(kw)==versions and
             _binding31(t,kw)==binding and t.npu.current_stream()==stream,"phase31 join")
    # The pinned caller only consumes the first result. No LSE requested.
    rec=dict(calls=receipts,joined=rows,axis=0,actual_fia_calls=len(parts),
             original_full_calls=0,table_shape=list(kw["block_table"].shape),
             table_stride=list(kw["block_table"].stride()),diagnostic=True)
    return (y,aux[0]),rec
'''


def render(obs):
    for module,pin in PINS.items():
        check(digest(Path(module.__file__))==pin,"phase31 source")
    site=batch.render(obs)
    start=site.index(b"        def fia(*args,**kwargs):")
    end=site.index(b"        # The wrapper applies",start)
    check(site[start:end].count(b"result=op(*args,**kwargs)")==1,"phase31 parent site")
    body=w.free21.patch(site,w.sha(site),[
        (site[start:end].decode(),HOOK),
        ("score_calls=1,returned_original=True",
         "score_calls=2,returned_original=False,joined_unmodified=True")])
    body+=("\n_CUTS_PHASE31="+repr(CUTS)+"\n_SCALARS_PHASE31="+repr(SCALARS)+
           "\n"+guard.LIVE+LIVE).encode()
    check(body.count(b"answer=op(**sub)")==1 and body.count(b"y=t.cat(parts,dim=0)")==1,
          "phase31 dispatch")
    compile(body,"<tw_observe.phase31>","exec")
    return body


def validate(cell):
    """Keep the original slot, version and linkage checks. Verify 2 score
    calls explicitly, without manufacturing a one-call batch31 receipt."""
    data=cell["logical_kv"]
    pre=data["pre"]
    b=pre["batch31"]
    rec=data["phase31"]
    slots=b["slots"]
    check(b["same_stream"] is b["operands_bound"] is b["joined_unmodified"] is True
          and b["returned_original"] is False and b["score_calls"]==2
          and rec["actual_fia_calls"]==len(rec["calls"])==2 and rec["original_full_calls"]==0
          and rec["diagnostic"] is True and rec["axis"]==0 and rec["post_bound"] is True
          and len(slots)==13 and pre["triangular"] is data["triangular"] is True
          and b["mask"]==pre["mask"]==data["mask"] and b["mask_dtype"]==pre["mask_dtype"]
          and b["table_dtype"]==pre["table_dtype"]=="torch.int32","phase31 scope")
    check(guard.audit_stamp(data),"phase31 guard")
    inputs=[]
    for i,s in enumerate(slots):
        width=kv.base.LENGTHS[i]
        check((s["slot"],s["first"],s["width"],s["n"])==(i,2*i,width,batch.LENS[i])
              and kv.review.valid(s["table"]) and all(len(s[f])==width and
              all(kv.review.valid(v) for v in s[f]) for f in ("query","score")),"slot geometry")
        for key in ("key","value"):
            check(set(s[key])==set(batch.PARTS) and
                  all(kv.review.valid(s[key][p]) for p in batch.PARTS[:1+width])
                  and (width==2 or s[key]["draft"] is None),"KV digest")
        committed={k:v for k,v in s.items() if k!="score"}
        inputs.append(sha256(json.dumps(committed,sort_keys=True).encode()).hexdigest())
    check(inputs==rec["post_inputs"],"phase31 post input")
    target=slots[11]
    check(all(target[k]==pre[k] for k in ("key","value","query")) and
          target["table"]==pre["table_bytes"] and target["score"]==cell["score"]
          and target["query"]==cell["query"],"phase31 target")
    shape,stride=rec["table_shape"],rec["table_stride"]
    check(len(shape)==2 and shape[0]>=13 and 260<=shape[1]<=8192 and stride==[shape[1],1],
          "phase31 table layout")
    guard_before=data["guard"]["before"]
    q_stride=guard_before["query"]["strides"]
    check(len(b["versions"])==4 and len(rec["post_versions"])==2,"phase31 versions")
    versions=b["versions"]+rec["post_versions"]
    for sub,(kind,lo,hi,start,end) in zip(rec["calls"],CUTS):
        q=sub["views"]["query"]
        table=sub["views"]["block_table"]
        check(sub["kind"]==kind and sub["slots"]==[lo,hi] and sub["rows"]==[start,end]
              and sub["q_lengths"]==(list(range(2,25,2)) if lo==0 else [1])
              and sub["kv_lengths"]==batch.LENS[lo:hi] and sub["scalars"]==SCALARS
              and q["source_view"] is table["source_view"] is sub["same_kv_mask"] is sub["same_stream"] is True
              and q["shape"]==sub["shape"]==[end-start,6,256] and q["stride"]==q_stride
              and q["offset"]==start*q_stride[0] and q["dtype"]==sub["dtype"]=="torch.bfloat16"
              and table["shape"]==[hi-lo,shape[1]] and table["stride"]==stride
              and table["offset"]==lo*stride[0] and table["dtype"]==b["table_dtype"]
              and sub["tables"]==[s["table"] for s in slots[lo:hi]]
              and sub["queries"]==[h for s in slots[lo:hi] for h in s["query"]]
              and sub["score"]==[h for s in slots[lo:hi] for h in s["score"]]
              and len(sub["versions"])==2,"phase31 child")
        lse=sub["lse"]
        check(lse is None or all(type(n) is int and n>=0 for n in lse) and
              (0 in lse or all(n==1 for n in lse)),"phase31 LSE")
        versions+=sub["versions"]
    check(len(rec["joined"])==25 and rec["joined"]==[z for a in rec["calls"] for z in a["score"]]
          and rec["joined"][22:24]==rec["calls"][0]["score"][22:24]==target["score"],
          "phase31 join")
    check(len(versions)==10 and all(len(v)==5 and all(type(n) is int and n>=0 for n in v)
          for v in versions) and versions[0][0]==guard_before["query"]["actual"] and
          versions[0][3]==guard_before["atten_mask"]["actual"],"phase31 counters")
    return dict(unreadable=[],changed=[k for k,col in zip(batch.FIELDS,zip(*versions))
                                      if len(set(col))!=1])


def extract(ctx,owner,arm,rows):
    verified=private(batch.extract,validate=validate)(ctx,owner,arm,rows)
    verified.update(diagnostic=True,phase_calls=0,phase_complete=False,
                    actual_inputs=["private query","live K","live V","private mask","live table views"],
                    version_scope="actual subcall operands",timing_credit=False,
                    all_slot_pre_only=False)
    if verified["complete"]:
        cells=[c for r in verified["ranks"] for c in r["layers"]]
        calls=sum(c["logical_kv"]["phase31"]["actual_fia_calls"] for c in cells)
        check(len(cells)==64 and calls==128 and verified["batch_checks"]==64,"phase31 coverage")
        missing={k:sum(c["logical_kv"]["guard"]["before"][k]["external"] is None for c in cells)
                 for k in ("query","atten_mask")}
        verified.update(phase_calls=calls,phase_complete=True,external_unreadable=missing)
    return verified


def compare(left,right):
    out=private(batch.compare,validate=validate)(left,right)
    out.update(arms_use_split=True,diagnostic=True,all_slot_pre_only=False)
    out["comparable"]=bool(out["comparable"] and all(z["phase_complete"] and z["phase_calls"]==128
                                                   and z["exact"] for z in (left,right)))
    return out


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
        private(split.main,audit=live.checked)(me)
