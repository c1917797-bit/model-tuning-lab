"""S79 live timing and private per-rank FLA examples. Never alter an output."""
from hashlib import sha256
from pathlib import Path
import json

PARENT="8bb7bdc2ac9d59e54a1a244242956fbd2f1067acd506613f35c03e93b0e0d28d"
ANCHOR=b"            answer=old(self,*a,**kw)"
CHANGED=b"""            if ctx.cudagraph_runtime_mode.name=="NONE" and _os41.getenv("Q38_WEAVE_DIR"):
                answer=_watch79(torch,where.parent,step+1,rows,lambda:old(self,*a,**kw))
            else:
                answer=old(self,*a,**kw)"""
LIVE=b'''
_seen79={}


def _host79(x):
    if x is None:
        return None
    if hasattr(x,"tolist"):
        x=x.tolist()
    if isinstance(x,(tuple,list)):
        return [_host79(y) for y in x]
    return int(x)


def _save79(t,root,step,slot,kw,res):
    # Keep logical raw bytes private. The return tensors may have a nontrivial
    # storage offset so record their shape and stride, never the whole storage.
    p=root/("s%d-f%d"%(step,slot))
    p.mkdir(mode=0o700)
    doc={}
    for name,x in list((k,kw[k]) for k in ("q","k","v","g","beta","initial_state"))+list(zip(("out","last"),res)):
        cpu=x.detach().cpu().contiguous()
        raw=memoryview(cpu.view(t.uint8).numpy()).cast("B")
        with (p/(name+".bin")).open("xb") as f:
            f.write(raw)
        doc[name]=dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype),
                       bytes=len(raw),sha256=_sha41(raw).hexdigest())
    meta=kw["prebuilt_meta"]
    doc.update(scale=float(kw["scale"]),cu=_host79(meta.cu_seqlens_host),
               chunks=_host79(meta.chunk_indices_chunk64_host),keep=_host79(meta.keep_meta))
    raw=(_json41.dumps(doc,sort_keys=True)+"\\n").encode()
    with (p/"meta.json").open("xb") as f:
        f.write(raw)
    return dict(name=p.name,sha256=_sha41(raw).hexdigest())


def _watch79(t,root,step,rows,call):
    # Only profile heterogeneous decode, and the 8th and 40th mixed batches.
    target=all(p>=32768 and q in (1,2) for _,p,q in rows)
    widths=[q for _,_,q in rows]
    if target and 1 in widths and 2 in widths:
        group="tail"
    elif max(widths)>256 and min(widths)<=2 and any(p>=32768 for _,p,q in rows):
        group="mixed"
    else:
        return call()
    n=_seen79.get(group,0)+1
    _seen79[group]=n
    if group=="mixed" and n not in (8,40):
        return call()
    from tw_capture import View,physical
    from vllm_ascend.ops import gdn
    dev=gdn.DeviceOperator
    rank=t.distributed.get_rank()
    _need41(physical(rank)==rank+2 and t.npu.current_device()==rank,"S79 device")
    dst=root/("private79-r%d"%rank)
    dst.mkdir(mode=0o700,exist_ok=True)
    _need41(not dst.is_symlink() and not dst.stat().st_mode & 0o077,"S79 private root")
    records=[]
    saved=[]
    trace=group=="mixed" or n in (1,2,9)
    def event():
        e=t.npu.Event(enable_timing=True)
        e.record()
        return e
    def timed(**kw):
        index=len(records)
        t0=event()
        ans=dev.fla_gdn_prefill(**kw)
        t1=event()
        records.append((t0,t1,int(kw["q"].shape[1])))
        if trace and index in (0,1,2,3):
            saved.append(_save79(t,dst,step,index,kw,ans))
        return ans
    gdn.DeviceOperator=View(dev,fla_gdn_prefill=timed)
    try:
        begin=event()
        result=call()
        end=event()
    finally:
        gdn.DeviceOperator=dev
    end.synchronize()
    line=dict(step=step,group=group,occurrence=n,rank=rank,pid=_os41.getpid(),
              widths=widths,queries=[m for _,_,m in records],saved=saved,
              layout=_sha41(_json41.dumps(rows,separators=(",",":")).encode()).hexdigest(),
              forward_us=begin.elapsed_time(end)*1000,
              us=[a.elapsed_time(b)*1000 for a,b,_ in records])
    mode="a" if _seen79.get("opened") else "x"
    _seen79["opened"]=True
    with (dst/"events.jsonl").open(mode) as out:
        print(_json41.dumps(line,separators=(",",":")),file=out)
    return result
'''


def render(blob):
    if sha256(blob).hexdigest()!=PARENT or blob.count(ANCHOR)!=1:
        raise ValueError("S60 probe changed")
    result=blob.replace(ANCHOR,CHANGED)+LIVE
    compile(result,"<S79>","exec")
    return result


def read(root):
    data=[]
    for rank in range(4):
        folder=root/("private79-r%d"%rank)
        if folder.is_symlink() or folder.stat().st_mode & 0o077:
            raise ValueError("unsealed directory")
        log=folder/"events.jsonl"
        events=[json.loads(line) for line in log.read_bytes().splitlines()]
        for item in events:
            if item["rank"]!=rank or len(item["queries"])!=len(item["us"]):
                raise ValueError("bad rank or time count")
            for sample in item["saved"]:
                meta=folder/sample["name"]/"meta.json"
                if sha256(meta.read_bytes()).hexdigest()!=sample["sha256"]:
                    raise ValueError("private sample digest")
        data.append(dict(events=len(events),calls=sum(len(x["us"]) for x in events),
                         samples=sum(len(x["saved"]) for x in events),
                         event_sha256=sha256(log.read_bytes()).hexdigest()))
    return data
