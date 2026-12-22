"""Private device-only replay of one live, four-shard FIA invocation.

No server hook, no path back to a model response. Each worker sees one
device. Rebuild only pages referenced by the active tokens. Use the same
allocations for A/B/B/A. Compare both tail sensitivity and batch grouping.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

LENGTHS = [33230,33234,33238,33244,33248,33252,33256,33262,33260,33262,33270,33274,33279]
KW = dict(input_layout="TND",num_heads=6,num_key_value_heads=1,scale=0.0625,
          sparse_mode=3,block_size=128,actual_seq_lengths=list(range(2,25,2))+[25],
          actual_seq_lengths_kv=LENGTHS)
PART = 128*256
BYTES = 260*PART*2
NAMES = {"q.bin","mask.bin","table.bin","score.bin"}|{f"{a}{i:02d}.bin" for a in "kv" for i in range(13)}


def require(cond, label):
    if not cond:
        raise ValueError(label)


def nitems(desc):
    shape, strides = desc["shape"],desc["stride"]
    require(len(shape)==len(strides) and shape and all(isinstance(j,int) and j>0
                for j in [*shape,*strides]) and desc["offset"]>=0,"storage")
    size=1
    for s,k in sorted(zip(strides,shape)):
        if k==1:
            continue
        require(s>=size,"overlapping view")
        size+=(k-1)*s
    return size + desc["offset"]


def layout(m):
    require(m["args"]==KW and set(m["files"])==NAMES,"FIA configuration")
    shape=m["shapes"]
    k,v=shape["key"],shape["value"]
    require(k["shape"]==v["shape"] and k["stride"]==v["stride"]
            and k["shape"][1:] in ([128,256],[128,1,256],[1,128,256])
            and k["stride"][0] in (PART,2*PART)
            and k["stride"][-1]==1 and k["shape"][0]>=260,"paged KV")
    if k["storage"]==v["storage"]:
        require(k["stride"][0]==2*PART and abs(k["offset"]-v["offset"])==PART,"KV pair")
    for name in ("query","key","value","score"):
        require(shape[name]["dtype"]=="torch.bfloat16","dtype")
    require(shape["query"]["shape"]==shape["score"]["shape"]==[25,6,256],"head geometry")
    b,mk=shape["block_table"],shape["atten_mask"]
    require(mk["shape"]==[2048,2048] and mk["dtype"] in ("torch.bool","torch.int8","torch.uint8")
            and b["dtype"] in ("torch.int32","torch.int64") and len(b["shape"])==2 and
            b["shape"][0]>=13 and b["shape"][1]>=260,"metadata")
    require(sum(nitems(shape[name])*8 for name in ("query","block_table","atten_mask"))<2**28
            and 2*(nitems(k)+nitems(v))<=16*1024**3,"capacity")


def get_source(directory,pin,rank):
    require(not directory.is_symlink() and directory.resolve(strict=True)==directory
            and directory.name==f"private31-r{rank}" and directory.stat().st_mode&0o077==0,"private capture")
    def blob(name,maxsize):
        path=directory/name
        require(path.is_file() and not path.is_symlink() and path.stat().st_mode&0o077==0 and
                0<path.stat().st_size<=maxsize,"private input")
        return path.read_bytes()
    payload=blob("manifest.json",1<<20)
    require(sha256(payload).hexdigest()==pin,"capture pin")
    m=json.loads(payload)
    require(m["schema"]=="capture31-v1" and m["rank"]==rank and m["physical"]==rank+2 and
            m["owner"]==directory.parent.parent.name and m["role"]==directory.parent.name and
            re.fullmatch(r"tw29-capture[ac]31\.[A-Za-z0-9]{8}",m["owner"]) and
            m["layer"]==3 and m["step"]==824,"scope")
    layout(m)
    def load(name):
        require(name in NAMES,"capture part")
        data=blob(name,BYTES)
        spec=m["files"][name]
        require(len(data)==spec["size"] and sha256(data).hexdigest()==spec["sha256"],"capture part hash")
        return bytearray(data)
    return m,load


def groups(mode):
    ids=list(range(13))
    if mode=="swap":
        ids[10],ids[11]=ids[11],ids[10]
    if mode=="split":
        return [ids[:12],ids[12:]]
    if mode=="isolate":
        return [ids[:11],[11],ids[12:]]
    require(mode in ("swap","original"),"mode")
    return [ids]


def inputs(t,m,load):
    meta=m["shapes"]
    def dtype(name):
        return getattr(t,meta[name]["dtype"].split(".")[1])
    def view(name,base=None):
        d=meta[name]
        if base is None:
            base=t.zeros(nitems(d),dtype=dtype(name),device="npu:0")
        return base.as_strided(d["shape"],d["stride"],d["offset"])
    def read(name,file):
        return t.frombuffer(load(file),dtype=dtype(name)).reshape(meta[name]["shape"])
    q=view("query").copy_(read("query","q.bin"))
    mask=view("atten_mask").copy_(read("atten_mask","mask.bin"))
    table=view("block_table")
    ids=t.frombuffer(load("table.bin"),dtype=dtype("block_table")).reshape(13,260).long()
    table[:13,:260].copy_(ids)
    pages=meta["key"]["shape"][0]
    require(int(ids.min())>=0 and int(ids.max())<pages and
            all(len(set(r))==260 for r in ids.tolist()),"page bounds")
    if meta["key"]["storage"]==meta["value"]["storage"]:
        backing=t.zeros(max(nitems(meta["key"]),nitems(meta["value"])),dtype=t.bfloat16,device=q.device)
        k,v=[view(name,backing) for name in ("key","value")]
    else:
        k,v=view("key"),view("value")
    tails=[]
    for a,z in zip("kv",(k,v)):
        seen={}
        for i,n in enumerate(LENGTHS):
            data=load(f"{a}{i:02d}.bin")
            raw=memoryview(data)
            require(len(data)==BYTES and not any(raw[n*512:]),"unused tail")
            for j,p in enumerate(ids[i].tolist()):
                h=sha256(raw[j*PART*2:(j+1)*PART*2]).digest()
                require(seen.setdefault(p,h)==h,"inconsistent shared page")
            # Populate the logical pages in host memory. No device index_copy_
            # on a view with interleaved strides.
            if i==0:
                host=t.zeros((pages,128,256),dtype=t.bfloat16)
            host.index_copy_(0,ids[i],t.frombuffer(data,dtype=t.bfloat16).view(260,128,256))
        z.copy_(host.view(z.shape))
        del host
        for i,n in enumerate(LENGTHS):
            last=int(ids[i,-1])
            require(int((ids==last).sum())==1,"shared terminal page")
            tails.append(z[last].view(128,256)[n%128:])
    return dict(KW,query=q,key=k,value=v,atten_mask=mask,block_table=table),tails,read("score","score.bin")


def schedule(ids):
    rows=[row for i in ids for row in range(i*2,min(i*2+2,25))]
    return rows,[sum(1 if i==12 else 2 for i in ids[:j+1]) for j in range(len(ids))]


def replay(t,op,body,mode):
    if mode in ("original","compact","table"):
        opts=dict(body)
        table=opts["block_table"]
        if mode=="compact":
            opts["block_table"]=table[:13,:260].contiguous()
        if mode=="table":
            opts["block_table"]=table.clone()
            opts["block_table"][:13,260:].fill_(int(table[0,0]))
        return op(**opts)[0].cpu().contiguous()
    out=t.empty((25,6,256),dtype=t.bfloat16)
    for ids in groups(mode):
        rows,widths=schedule(ids)
        def select(view,idx):
            return view.index_select(0,t.tensor(idx,dtype=t.int64,device=view.device))
        kw=dict(body,query=select(body["query"],rows),block_table=select(body["block_table"],ids),
                actual_seq_lengths=widths,actual_seq_lengths_kv=[LENGTHS[i] for i in ids])
        if mode in ("split","isolate"):
            kw.update(query=body["query"][rows[0]:rows[-1]+1],
                      block_table=body["block_table"][ids[0]:ids[-1]+1])
        y,lse=op(**kw)
        if mode=="split":
            require(kw["block_table"].dtype==t.int32 and kw["block_table"].is_contiguous() and
                    (lse is None or t.is_tensor(lse) and lse.numel()<=1),"TND subcall metadata")
        y=y.cpu()
        require(tuple(y.shape)==(len(rows),6,256),"subscore")
        for j,r in enumerate(rows):
            out[r].copy_(y[j])
    return out


def delta(t,z,y):
    mask=z.view(t.int16)!=y.view(t.int16)
    need=mask.sum(-1)
    return dict(count=int(mask.sum()),rows={i:row.tolist() for i,row in enumerate(need) if bool(row.any())})


def run(rank,physical,directory,pin):
    m,load=get_source(directory,pin,rank)
    import torch as t
    import torch_npu as npu
    from tw_capture import physical as card
    t.set_num_threads(1)
    t.npu.set_device(0)
    require(card(0)==physical==rank+2 and t.npu.device_count()==1,"physical mapping")
    with t.no_grad():
        kw,tails,live=inputs(t,m,load)
        t.npu.synchronize()
        ref=None
        records=[]
        results=[]
        for mode,fill in (("original",0),("original",0.125),("original",0.125),("original",0),
                          ("swap",0),("split",0),("isolate",0),("original",0),
                          ("compact",0),("table",0),("split",0),("original",0)):
            for view in tails:
                view.fill_(fill)
            versions=[v._version for v in kw.values() if t.is_tensor(v)]
            y=replay(t,npu.npu_fused_infer_attention_score,kw,mode)
            require(versions==[v._version for v in kw.values() if t.is_tensor(v)],"input version change")
            require(tuple(y.shape)==(25,6,256) and y.dtype==t.bfloat16 and bool(t.isfinite(y).all()),"score")
            if ref is None:
                ref=y
            results.append(y)
            cpu=y.view(t.int16).numpy()
            heads=[[sha256(z).hexdigest() for z in row] for row in cpu]
            records.append(dict(mode=mode,inactive_tail=fill,heads=heads,live=delta(t,live,y),first=delta(t,ref,y),
                                sha256=sha256(y.view(t.int16).numpy()).hexdigest()))
        same=lambda a,b: t.equal(results[a].view(t.int16),results[b].view(t.int16))
        stable=same(0,3) and same(0,7) and same(0,11) and same(1,2)
        return dict(rank=rank,physical=card(0),manifest=pin,owner=m["owner"],rows=records,
                    split_repeat=same(5,10),table_shape=list(kw["block_table"].shape),
                    table_stride=list(kw["block_table"].stride()),stable=stable,tail_sensitive=stable and not same(0,1),
                    live_equal=records[0]["live"]["count"]==0,live_gate=False,
                    source=sha256(Path(__file__).read_bytes()).hexdigest(),torch=t.__version__,torch_npu=npu.__version__)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--rank",type=int,required=True,choices=range(4))
    p.add_argument("directory",type=Path)
    p.add_argument("pin")
    a=p.parse_args()
    res=run(a.rank,2+a.rank,a.directory,a.pin)
    print(json.dumps(res,sort_keys=True,allow_nan=False))
    raise SystemExit(0 if res["live_equal"] and res["stable"] and not any(x["first"]["count"] for x in res["rows"]) else 2)
