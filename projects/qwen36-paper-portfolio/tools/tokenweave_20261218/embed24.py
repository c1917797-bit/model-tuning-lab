"""Single-device Qwen3.8-27B layer-0 TP4 reconstruction for state24 diagnostics.

The caller owns device selection. No model server, collective, file writes,
or device access on import. rank is a *logical weight shard*, not a device.

    model = load_rank(2, "npu:0", qkvz_format=2)
    snap = model.snapshots(prompt[start:start+q], offset=offset, total=rows)
    # Optional frame_ids contains all rows in the original worker order.
    tensors = model.project(prompt[start:start+q], offset=offset, frame_ids=frame_ids)

Only the selected rows are returned. Without frame_ids, rows outside the
selection are filled with zero embeddings. A direct vocabulary lookup models
the union of the four disjoint embedding shards. It does not execute HCCL.
"""
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

MODEL=Path("/home/chicaihong/ascend/qwen38-runtime.gnYVlVHs/model")
INDEX="77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df"
TP=4
HIDDEN=5120
VOCAB=248320
KEY_WIDTH=2048
VALUE_WIDTH=6144
HEADS=48
EPS=1e-6
MAX_ROWS=8064
ROOT="model.language_model."
LAYER=ROOT+"layers.0."
NAMES={"embed":ROOT+"embed_tokens.weight","norm":LAYER+"input_layernorm.weight",
       **{k:LAYER+"linear_attn.in_proj_"+k+".weight" for k in ("qkv","z","b","a")}}
OUTPUTS=("norm_in","qkv","z","ba","b","a")


def check(ok,message):
    if not ok:
        raise ValueError(message)


def _shapes():
    return dict(embed=[VOCAB,HIDDEN],norm=[HIDDEN],qkv=[KEY_WIDTH*2+VALUE_WIDTH,HIDDEN],
                z=[VALUE_WIDTH,HIDDEN],b=[HEADS,HIDDEN],a=[HEADS,HIDDEN])


def _stat(path):
    stat=path.stat()
    return stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns


def _ranges(root):
    """Bind the frozen index and validate only the six requested header entries."""
    index=root/"model.safetensors.index.json"
    check(sys.byteorder=="little" and root.is_dir() and not root.is_symlink() and
          index.is_file() and not index.is_symlink(),"index path")
    data=index.read_bytes()
    check(sha256(data).hexdigest()==INDEX,"model index drift")
    mapping=json.loads(data)["weight_map"]
    headers,info={},{}
    for k,shape in _shapes().items():
        key=NAMES[k]
        name=mapping[key]
        path=root/name
        check(Path(name).name==name and name.endswith(".safetensors") and
              path.is_file() and not path.is_symlink(),"invalid shard path")
        if path not in headers:
            identity=_stat(path)
            with path.open("rb") as f:
                size=int.from_bytes(f.read(8),"little")
                check(0<size<=min(identity[2]-8,100_000_000),"header size")
                headers[path]=identity,8+size,json.loads(f.read(size))
        identity,base,hdr=headers[path]
        entry=hdr[key]
        a,b=entry["data_offsets"]
        length=2*HIDDEN*(shape[0] if len(shape)>1 else 1)
        check(entry["dtype"]=="BF16" and entry["shape"]==shape and
              all(type(n) is int for n in (a,b)) and 0<=a<b<=identity[2]-base and
              b-a==length and a%2==0,"weight ABI "+k)
        info[k]=NS(path=path,offset=base+a,rows=length//(2*HIDDEN),identity=identity)
    return info


def _host_rows(t,info,runs):
    """Read contiguous runs directly into one compact BF16 allocation."""
    n=sum(count for _,_,count in runs)
    result=t.empty((n,HIDDEN),device="cpu",dtype=t.bfloat16)
    buf=memoryview(result.view(t.uint8).numpy()).cast("B")
    stride=HIDDEN*2
    dest=0
    for key,group in groupby(runs,key=lambda v:v[0]):
        r=info[key]
        with r.path.open("rb") as f:
            for _,start,count in group:
                check(0<=start<start+count<=r.rows,"row extent")
                f.seek(r.offset+stride*start)
                size=stride*count
                check(f.readinto(buf[dest:dest+size])==size,"short weight read")
                dest+=size
    for k in {v[0] for v in runs}:
        check(_stat(info[k].path)==info[k].identity,"shard changed "+k)
    return result


def _rank_runs(rank):
    check(type(rank) is int and 0<=rank<TP and
          all(v%TP==0 for v in (KEY_WIDTH,VALUE_WIDTH,HEADS,VOCAB)),"TP rank or shape")
    def part(key,offset,width):
        n=width//TP
        return key,offset+n*rank,n
    return dict(norm=[("norm",0,1)],
                qkvz=[part("qkv",0,KEY_WIDTH),part("qkv",KEY_WIDTH,KEY_WIDTH),
                      part("qkv",KEY_WIDTH*2,VALUE_WIDTH),part("z",0,VALUE_WIDTH)],
                ba=[part("b",0,HEADS),part("a",0,HEADS)])


def _ids(ids):
    if hasattr(ids,"tolist"):
        ids=ids.tolist()
    vals=list(ids)
    check(0<len(vals)<=MAX_ROWS and all(type(v) is int and 0<=v<VOCAB for v in vals),
          "token shape or vocabulary")
    return vals


def _operators(t,gemm):
    op=getattr(t.ops._C_ascend,"npu_gemma_rms_norm",None)
    if op is None:
        from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op
        bootstrap_custom_op_env()
        enable_custom_op()
        op=t.ops._C_ascend.npu_gemma_rms_norm
    check(gemm in ("auto","native","linear"),"gemm selection")
    fn=getattr(t.ops.vllm,"unquantized_gemm",None)
    if gemm=="linear" or (gemm=="auto" and fn is None):
        return op,t.nn.functional.linear,"torch.nn.functional.linear"
    check(fn is not None,"vllm.unquantized_gemm not registered")
    return op,fn,"torch.ops.vllm.unquantized_gemm"


def _device_weight(t,host,device,fmt):
    import torch_npu
    w=host.to(device)
    if fmt==29:
        w=torch_npu.npu_format_cast(w,29)
    check(int(torch_npu.get_npu_format(w))==fmt,"weight format")
    return w


def _raw(t,x):
    return memoryview(x.view(t.uint8).numpy()).cast("B")


def snapshot(t,value):
    """Match state24_fx._snapshot24(cells=True), without a full host tensor copy."""
    digest=sha256()
    grid=[]
    for i in range(0,len(value),1024):
        x=value[i:i+1024].detach().cpu().contiguous()
        check(bool(t.isfinite(x).all()),"nonfinite output")
        buf=_raw(t,x)
        digest.update(buf)
        step=64*(len(buf)//len(x))
        grid.extend(sha256(buf[s:s+step]).hexdigest() for s in range(0,len(buf),step))
    return dict(dtype=str(value.dtype),shape=list(value.shape),sha=digest.hexdigest(),grid=grid)


class Rank:
    def __init__(self,t,device,rank,info,weights,norm,gemm,manifest):
        self.t,self.device,self.rank=t,device,rank
        self.info,self.weights=info,weights
        self.norm,self.gemm,self.manifest=norm,gemm,manifest

    def embedding(self,ids,*,local_only=False):
        """Read only unique vocabulary rows. local_only zeros other TP owners."""
        t=self.t
        seq=_ids(ids)
        lo=self.rank*(VOCAB//TP)
        selected=sorted(set(v for v in seq if not local_only or lo<=v<lo+VOCAB//TP))
        if not selected:
            return t.zeros((len(seq),HIDDEN),device=self.device,dtype=t.bfloat16)
        runs=[]
        for i in selected:
            if runs and runs[-1][1]+runs[-1][2]==i:
                key,start,n=runs[-1]
                runs[-1]=key,start,n+1
            else:
                runs.append(("embed",i,1))
        table=_host_rows(t,self.info,runs).to(self.device)
        lookup={v:j for j,v in enumerate(selected)}
        ix=t.tensor([lookup.get(v,0) for v in seq],device=self.device,dtype=t.long)
        x=t.nn.functional.embedding(ix,table)
        if local_only:
            mask=t.tensor([v not in lookup for v in seq],device=self.device,dtype=t.bool)
            x.masked_fill_(mask.unsqueeze(-1),0)
        return x

    def project(self,ids,*,offset=0,total=None,frame_ids=None):
        """Run GEMMs at full frame width, then return target-only views."""
        t=self.t
        seq=_ids(ids)
        frame=_ids(frame_ids) if frame_ids is not None else None
        check(type(offset) is int and offset>=0,"offset")
        end=offset+len(seq)
        if total is None:
            total=len(frame) if frame is not None else end
        check(type(total) is int and end<=total<=MAX_ROWS,"frame extent")
        target=slice(offset,end)
        with t.inference_mode():
            if frame is not None:
                check(len(frame)==total and frame[target]==seq,"frame token mismatch")
                x=self.embedding(frame)
            elif total==len(seq):
                x=self.embedding(seq)
            else:
                x=t.zeros((total,HIDDEN),dtype=t.bfloat16,device=self.device)
                x[target].copy_(self.embedding(seq))
            norm=self.norm(x,self.weights["norm"],EPS)[0]
            del x
            wide=self.gemm(norm,self.weights["qkvz"],None)
            ba=self.gemm(norm,self.weights["ba"],None)
            cut=(2*KEY_WIDTH+VALUE_WIDTH)//TP
            check(all(v.dtype==t.bfloat16 and tuple(v.shape)==(total,n) for v,n in
                      ((norm,HIDDEN),(wide,cut+VALUE_WIDTH//TP),(ba,2*HEADS//TP))),"projection ABI")
            return dict(norm_in=norm[target],qkv=wide[target,:cut],z=wide[target,cut:],
                        ba=ba[target],b=ba[target,:HEADS//TP],a=ba[target,HEADS//TP:])

    def snapshots(self,ids,*,offset=0,total=None,frame_ids=None,fields=OUTPUTS):
        chosen=tuple(fields)
        check(chosen and len(set(chosen))==len(chosen) and set(chosen)<=set(OUTPUTS),"fields")
        out=self.project(ids,offset=offset,total=total,frame_ids=frame_ids)
        return {key:snapshot(self.t,out[key]) for key in chosen}


def load_rank(rank,device,*,model=MODEL,qkvz_format=2,ba_format=2,gemm="auto",pins=None):
    """Load one TP shard. Pass a device already selected by the caller."""
    runs=_rank_runs(rank)
    check(qkvz_format in (2,29) and ba_format in (2,29),"ND or NZ required")
    info=_ranges(Path(model))
    import torch as t
    if isinstance(device,int):
        device=f"npu:{device}"
    if str(device).startswith("npu"):
        import torch_npu  # noqa: F401
    norm,projection,implementation=_operators(t,gemm)
    formats=dict(norm=2,qkvz=qkvz_format,ba=ba_format)
    weights={}
    hashes={}
    with t.inference_mode():
        for key,pieces in runs.items():
            raw=_host_rows(t,info,pieces)
            hashes[key]=sha256(_raw(t,raw)).hexdigest()
            if pins is not None:
                check(pins[key]==hashes[key],"rank weight drift "+key)
            w=raw.flatten() if key=="norm" else raw
            weights[key]=_device_weight(t,w,device,formats[key])
            del w,raw
    manifest=dict(index=INDEX,rank=rank,tp=TP,formats=formats,weight_sha256=hashes,
                  norm="torch.ops._C_ascend.npu_gemma_rms_norm",eps=EPS,gemm=implementation,
                  embedding="selected rows, no collective",order=["q","k","v","z","b","a"])
    return Rank(t,device,rank,info,weights,norm,projection,manifest)
