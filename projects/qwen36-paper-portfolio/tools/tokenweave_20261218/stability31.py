"""Try to reproduce the live FIA transient with the exact logical input.
Reassign pages only in private replay buffers. Never touch a running service.
"""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import replay31 as base
from replay31 import require

REPS=128
LAYOUTS=("original","rotate","reverse","original")
SOURCE="b89d37cafc31137543f6f3d7bee7242f1e996cdf3d482c5a7aa5ba184ca8f937"


def plan(n,mode):
    if n<260:
        raise ValueError("too few pages")
    if mode=="original":
        return list(range(n))
    if mode=="rotate":
        return [(i+127)%n for i in range(n)]
    if mode=="reverse":
        return list(reversed(range(n)))
    raise ValueError(mode)


def crosscheck(t,kw,load):
    # Compare every live logical byte before the next experiment. Compare
    # only active rows, never use inactive tails to make a positive claim.
    tab=kw["block_table"][:13,:260].long()
    total=0
    for j,n in enumerate(base.LENGTHS):
        for short,name in (("k","key"),("v","value")):
            data=load(f"{short}{j:02d}.bin")
            got=kw[name].index_select(0,tab[j]).view(-1,256)[:n].cpu().contiguous()
            require(sha256(got.view(t.int16).numpy()).digest()==sha256(data[:n*512]).digest(),"logical KV")
            total+=n
    return total


def sweep(t,op,kw,live):
    def one():
        return op(**kw)[0]
    # Do not time, synchronize or hash heads between the 128 calls. Record
    # versions, then compare the stacked outputs bitwise after returning.
    seen=[]
    for i in range(REPS):
        y=one()
        require(tuple(y.shape)==(25,6,256) and y.dtype==t.bfloat16,"result shape")
        seen.append(y)
    require(len(set(x.data_ptr() for x in seen))==REPS,"output alias")
    cpu=t.stack(seen).cpu().contiguous()
    require(bool(t.isfinite(cpu).all()),"nonfinite")
    bits=cpu.view(t.int16)
    unequal=(bits!=live.view(t.int16)).sum((-2,-1))
    first=(bits!=bits[:1]).sum((-2,-1))
    return dict(unique=len({sha256(i.numpy()).digest() for i in bits}),
                changed_vs_live=int(unequal.sum()),different_calls=int(unequal.any(-1).sum()),
                changed_vs_repeat=int(first.sum()),changed_rows=unequal.sum(0).tolist(),
                series=sha256(bits.numpy()).hexdigest())


def reorder(t,op,body,live):
    # All device destinations, including Q/table and workspace, stay fixed.
    # A and B use identical index_select/copy paths. No extra storage aliases.
    q,table=body["query"],body["block_table"]
    q0,tab0=q.clone(),table.clone()
    require(table.shape==(13,266) and table.is_contiguous(),"source stride")
    ws=op._npu_fused_infer_attention_score_get_max_workspace(**body)
    y=t.empty(q.shape,dtype=q.dtype,device=q.device)
    lse=t.empty(1,dtype=q.dtype,device=q.device)
    require(0<ws.numel()*ws.element_size()<=224*1024**2 and ws.is_contiguous() and
            ws.storage_offset()==0 and ws.numel()*ws.element_size()<=ws.untyped_storage().nbytes()<=224*1024**2,"workspace")
    tensors=[q,table,ws,y,lse,q0,tab0,body["key"],body["value"],body["atten_mask"]]
    require(len({x.untyped_storage().data_ptr() for x in tensors})==len(tensors)-1,"private buffers")
    addresses=[x.data_ptr() for x in tensors]
    answers=[]
    for pair in ((7,9),(10,11)):
        data=[]
        for change in (False,True,True,False):
            order=list(range(13))
            a,b=pair
            if change:
                order[a],order[b]=order[b],order[a]
            rows,widths=base.schedule(order)
            descriptors=[base.LENGTHS[k] for k in order]
            require(widths==base.KW["actual_seq_lengths"] and
                    (a==10 or descriptors==base.LENGTHS),"order")
            q.copy_(q0.index_select(0,t.tensor(rows,dtype=t.long,device=q.device)))
            table.copy_(tab0.index_select(0,t.tensor(order,dtype=t.long,device=q.device)))
            kw=dict(body,actual_seq_lengths_kv=descriptors)
            ws.zero_()
            y.zero_()
            lse.zero_()
            out=op.npu_fused_infer_attention_score.out(**kw,workspace=ws,out=[y,lse])
            require([x.data_ptr() for x in tensors]==addresses and out[0].data_ptr()==y.data_ptr(),"pointers")
            canon=y.cpu().index_select(0,t.tensor(rows,dtype=t.long,device="cpu"))
            require(bool(t.isfinite(canon).all()),"finite")
            data.append(canon)
        answers.append(dict(pair=list(pair),changed_lengths=a==10,
                            A_live=base.delta(t,live,data[0]),B_live=base.delta(t,live,data[1]),
                            AA=base.delta(t,data[0],data[3]),BB=base.delta(t,data[1],data[2]),
                            BA=base.delta(t,data[0],data[1])))
    require(t.equal(q,q0) and t.equal(table,tab0),"restore")
    return answers


def run(rank,directory,pin):
    require(sha256(Path(base.__file__).read_bytes()).hexdigest()==SOURCE,"pinned replay")
    m,load=base.get_source(directory,pin,rank)
    import torch as t
    import torch_npu as npu
    from tw_capture import physical
    t.set_num_threads(1)
    t.npu.set_device(0)
    require(physical(0)==rank+2 and t.npu.device_count()==1,"mapping")
    with t.no_grad():
        kw,_,live=base.inputs(t,m,load)
        k,v,table=(kw[key] for key in ("key","value","block_table"))
        require(k.untyped_storage().data_ptr()==v.untyped_storage().data_ptr() and
                k.storage_offset()==0 and v.storage_offset()==base.PART and
                tuple(k.stride())==tuple(v.stride())==(2*base.PART,256,1),"interleaved KV")
        pages=len(k)
        both=k.as_strided((pages,2*base.PART),(2*base.PART,1))
        clean=both.clone()
        ids=table[:13,:260].cpu().long()
        rows=[]
        for mode in LAYOUTS:
            to=plan(pages,mode)
            inv=[0]*pages
            for i,j in enumerate(to):
                inv[j]=i
            require(sorted(to)==list(range(pages)),"not a bijection")
            # Move pairs at exactly the same base address without a
            # scatter into interleaved storage.
            mapped=t.tensor(to,dtype=t.long,device="cpu")[ids]
            both.copy_(clean.index_select(0,t.tensor(inv,device=k.device,dtype=t.long)))
            table[:13,:260].copy_(mapped.to(t.int32))
            count=crosscheck(t,kw,load)
            before=[x._version for x in kw.values() if t.is_tensor(x)]
            r=sweep(t,npu.npu_fused_infer_attention_score,kw,live)
            require(before==[x._version for x in kw.values() if t.is_tensor(x)],"mutated input")
            rows.append(dict(mode=mode,kv_rows=count,**r))
        swaps=reorder(t,npu,kw,live)
        return dict(reorder=swaps,owner=m["owner"],rank=rank,physical=physical(0),manifest=pin,
                    calls_per_layout=REPS,layouts=rows,numerical_only=True,formal=False,
                    source=sha256(Path(__file__).read_bytes()).hexdigest(),
                    exact=all(not x["changed_vs_live"] for x in rows)
                    and all(not x[name]["count"] for x in swaps for name in ("AA","BB","A_live","B_live")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--rank",type=int,required=True,choices=range(4))
    p.add_argument("directory",type=Path)
    p.add_argument("pin")
    a=p.parse_args()
    res=run(a.rank,a.directory,a.pin)
    print(json.dumps(res,sort_keys=True,allow_nan=False))
    raise SystemExit(0 if res["exact"] else 2)
