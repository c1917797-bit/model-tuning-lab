"""Capture the bound layer-3 stream31 frame once, under its private MAIN owner.
Never export, replay or alter model operands. Only hash visible file contents.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import sys
import stream31 as stream
from stream31 import check,digest,w,private,split,live,pair,batch

PIN="01b2a5e65f6a09216d50a6767b0f0f7387fb6f9f2084f317981caff811f510dc"
LIVE=r'''
class _Capture31:
    def __init__(self,t,kw):
        import re,sys,stat,shutil
        from tw_capture import physical,sha
        self.f=None
        self.dir=None
        self.files={}
        self.stores={}
        rank=t.distributed.get_rank()
        trace=Path(os.environ["Q38_OBSERVE"])
        role=trace.parent
        owner=role.parent
        root=owner.parent
        tag={"Aobs":"tw29-capturea31","Bobs":"tw29-capturec31"}.get(role.name)
        _check21(sys.platform=="linux" and sys.byteorder=="little" and rank in range(4)
                 and rank==t.npu.current_device() and physical(rank)==rank+2
                 and t.distributed.get_world_size()==4 and os.getuid()==os.geteuid()
                 and str(root)==_CAPROOT31 and root.is_absolute() and trace.name=="q38_observe"
                 and trace.resolve(strict=True)==trace and tag and
                 re.fullmatch(re.escape(tag)+r"\.[A-Za-z0-9]{8}",owner.name)
                 and os.environ.get("QWEN_RUN_EVIDENCE",str(owner))==str(owner)
                 and not (owner/"exit_code").exists(),"capture31 owner")
        for p in (owner,role,trace):
            s=p.lstat()
            _check21(stat.S_ISDIR(s.st_mode) and s.st_uid==os.getuid() and
                     not (s.st_mode&0o077),"capture31 privacy")
        source=role/"site"/"tw_observe.py"
        entry=role/"ENTRY_PLAN.json"
        for p in (entry,source):
            s=p.lstat()
            _check21(p.resolve(strict=True)==p and stat.S_ISREG(s.st_mode)
                     and s.st_uid==os.getuid() and s.st_nlink==1,"capture31 site")
        raw=entry.read_bytes()
        plan=json.loads(raw)
        pin=sha(source)
        _check21(Path(__file__).resolve(strict=True)==source and plan["arm"]==role.name and
                 plan["plugin_env"]["Q38_OBSERVE"]==str(trace) and
                 plan["plugin_hashes"]["tw_observe.py"]==pin and
                 shutil.disk_usage(role).free>4*(1<<30),"capture31 identity or space")
        name="private31-r%d"%rank
        flags=os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW
        base=os.open(role,flags)
        try:
            _check21(os.path.samestat(os.fstat(base),role.lstat()),"capture31 changed owner")
            os.mkdir(name,0o700,dir_fd=base)
            self.dir=os.open(name,flags,dir_fd=base)
            _check21(stat.S_IMODE(os.fstat(self.dir).st_mode)==0o700 and
                     os.path.samestat(os.fstat(self.dir),(role/name).lstat()),"capture31 directory")
        finally:
            os.close(base)
        self.doc=dict(schema="capture31-v1",owner=owner.name,role=role.name,rank=rank,logical=rank,
                      physical=rank+2,step=824,layer=3,source=pin,entry_sha256=sha256(raw).hexdigest(),
                      shapes={k:self.desc(kw[k]) for k in _FIELDS31},
                      args={k:(list(v) if k.startswith("actual_seq_lengths") else v)
                            for k,v in kw.items() if k not in _FIELDS31})

    def desc(self,x):
        ptr=x.untyped_storage().data_ptr()
        return dict(shape=list(x.shape),stride=list(x.stride()),offset=x.storage_offset(),
                    storage=self.stores.setdefault(ptr,len(self.stores)),dtype=str(x.dtype))

    def put(self,name,array,*,end=True,kv=False):
        _check21(self.dir is not None and name==Path(name).name and name not in self.files,
                 "capture31 duplicate")
        if self.f is None:
            self.name=name
            self.h=sha256()
            self.n=0
            self.f=os.fdopen(os.open(name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,
                                     0o600,dir_fd=self.dir),"wb",buffering=0)
            _check21(os.fstat(self.f.fileno()).st_mode&0o777==0o600,"capture31 mode")
        _check21(self.name==name,"capture31 interleaved file")
        def write(buf):
            m=memoryview(buf).cast("B")
            self.h.update(m)
            self.n+=len(m)
            while m:
                count=self.f.write(m)
                _check21(count and count>0,"capture31 short write")
                m=m[count:]
        write(array)
        if end:
            if kv:
                tail=260*128*512-self.n
                _check21(0<=tail<128*512,"capture31 tail")
                if tail:
                    write(bytes(tail))
            self.f.close()
            self.f=None
            self.files[name]=dict(size=self.n,sha256=self.h.hexdigest())

    def finish(self,result):
        _check21(len(self.files)==30 and self.f is None,"capture31 coverage")
        self.doc["shapes"]["score"]=self.desc(result[0])
        raw=json.dumps(dict(self.doc,files=self.files),sort_keys=True,allow_nan=False).encode()+b"\n"
        self.put("manifest.json",raw)
        os.close(self.dir)
        self.dir=None
        return sha256(raw).hexdigest()

    def __del__(self):
        if getattr(self,"f",None) is not None:
            self.f.close()
        if getattr(self,"dir",None) is not None:
            os.close(self.dir)
'''


def render(obs,scope):
    check(digest(Path(stream.__file__))==PIN,"unbound stream")
    src=stream.render(obs)
    body=w.free21.patch(src,w.sha(src),[
        ("    target=_readfull30(t,kw,layer)",
         "    cap=_Capture31(t,kw) if layer==3 else None\n    target=_readfull30(t,kw,layer,cap)"),
        ("def _readfull30(t,kw,layer):","def _readfull30(t,kw,layer,cap=None):"),
        ("logical=_pagesfull30(t,kw,layer)","logical=_pagesfull30(t,kw,layer,cap)"),
        ("def _pagesfull30(t,kw,layer):","def _pagesfull30(t,kw,layer,cap):"),
        ("table.detach().clone(),t.npu.current_stream()))","table.detach().clone(),t.npu.current_stream()),cap)"),
        ("def _describe_kv29(t,held):","def _describe_kv29(t,held,cap):"),
        ("key=_logical_kv29(t,k,selected,p,n)",'key=_logical_kv29(t,k,selected,p,n,cap,"k11.bin")'),
        ("value=_logical_kv29(t,v,selected,p,n)",'value=_logical_kv29(t,v,selected,p,n,cap,"v11.bin")'),
        ("def _logical_kv29(t,x,index,p,n):","def _logical_kv29(t,x,index,p,n,cap,name):"),
        ("        rows+=count","        if cap: cap.put(name,raw,end=rows+count==n,kv=True)\n        rows+=count"),
        ("    m=mask.cpu().contiguous().numpy()",'    m=mask.cpu().contiguous().numpy()\n    if cap: cap.put("mask.bin",m)'),
        ("def _slothash31(t,x,ids,n,width):","def _slothash31(t,x,ids,n,width,cap,name):"),
        ('    _check21(raw.shape==(n,256),"batch length")',
         '    _check21(raw.shape==(n,256),"batch length")\n    if cap: cap.put(name,raw,kv=True)'),
        ("key=_slothash31(t,k,ids,n,width)",'key=_slothash31(t,k,ids,n,width,cap,"k%02d.bin"%i)'),
        ("val=_slothash31(t,v,ids,n,width)",'val=_slothash31(t,v,ids,n,width,cap,"v%02d.bin"%i)'),
        ("    queries=_pair29(t,q.detach())",
         '''    if cap:
        cap.put("table.bin",table.numpy())
        host=q.detach().cpu().contiguous()
        cap.put("q.bin",host.view(t.int16).numpy())
        queries=_pair29(t,host)
    else:
        queries=_pair29(t,q.detach())'''),
        ("    return target,stream,signature","    return target,stream,signature,cap"),
        ("    target,stream,signature=entered","    target,stream,signature,cap=entered"),
        ('    scores,batch["heads31"]=_heads31(t,result[0])',
         '''    scores,batch["heads31"]=_heads31(t,result[0],cap)
    if cap: batch["capture31"]=cap.finish(result)'''),
        ("def _heads31(t,x):","def _heads31(t,x,cap):"),
        ("    rows=_pair29(t,host)",'    if cap: cap.put("score.bin",host.view(t.int16).numpy())\n    rows=_pair29(t,host)')])
    body+=("\n_CAPROOT31="+repr(str(scope))+"\n").encode()+LIVE.encode()
    compile(body,"<tw_observe.capture31>","exec")
    return body


def prepare(helpers,side,observer=None):
    from types import SimpleNamespace
    check(side in ("A","C"),"capture A/C only")
    scope=helpers.parent.parent.resolve(strict=True)
    job=split.prepare(helpers,side,SimpleNamespace(render=lambda obs:render(obs,scope),
                                                extract=extract,__file__=__file__))
    check(job.ctx.scope==scope,"capture MAIN root")
    return job


def verify_files(root,rank,source,data):
    import struct
    directory=root/f"private31-r{rank}"
    check(directory.resolve(strict=True)==directory and stat.S_ISDIR(directory.lstat().st_mode)
          and stat.S_IMODE(directory.lstat().st_mode)==0o700 and directory.stat().st_uid==os.getuid(),
          "private directory")
    names={f"{kind}{slot:02d}.bin" for slot in range(13) for kind in ("k","v")}
    names.update(("q.bin","mask.bin","table.bin","score.bin"))
    check({f.name for f in directory.iterdir()}==names|{"manifest.json"},"file coverage")
    for path in directory.iterdir():
        s=path.lstat()
        check(stat.S_ISREG(s.st_mode) and stat.S_IMODE(s.st_mode)==0o600 and s.st_nlink==1 and
              s.st_uid==os.getuid(),"private file")
    raw=(directory/"manifest.json").read_bytes()
    check(sha256(raw).hexdigest()==data["capture31"],"missing sampler link")
    doc=json.loads(raw)
    check(doc["schema"]=="capture31-v1" and doc["rank"]==doc["logical"]==rank
          and doc["physical"]==rank+2 and doc["step"]==824 and doc["layer"]==3
          and doc["owner"]==root.parent.name and doc["role"]==root.name
          and doc["entry_sha256"]==digest(root/"ENTRY_PLAN.json") and doc["source"]==source
          and set(doc["files"])==names and set(doc["shapes"])==set(batch.FIELDS)|{"score"},
          "manifest binding")
    check(doc["args"]==dict(input_layout="TND",num_heads=6,num_key_value_heads=1,scale=0.0625,
                            sparse_mode=3,block_size=128,actual_seq_lengths=list(range(2,25,2))+[25],
                            actual_seq_lengths_kv=batch.LENS),"score ABI")
    table_type=data["table_dtype"]
    width={"torch.int32":4,"torch.int64":8}[table_type]
    size={"q.bin":25*6*512,"score.bin":25*6*512,"mask.bin":2048**2,"table.bin":13*260*width}
    for name in sorted(names):
        p=directory/name
        n=size.get(name,260*128*512)
        check(p.stat().st_size==n and doc["files"][name]["size"]==n,"payload length")
        with p.open("rb") as f:
            buf=f.read(n)
        check(len(buf)==n and sha256(buf).hexdigest()==doc["files"][name]["sha256"],"payload digest")
        v=memoryview(buf)
        if name=="mask.bin":
            check(sha256(v).hexdigest()==data["mask"],"mask")
        elif name=="table.bin":
            for j,slot in enumerate(data["slots"]):
                z=v[j*260*width:(j+1)*260*width]
                ids=struct.unpack("<260"+("i" if width==4 else "q"),z)
                check(sha256(z).hexdigest()==slot["table"] and min(ids)>=0 and len(set(ids))==260
                      and max(ids)<doc["shapes"]["key"]["shape"][0],"table")
        elif name in ("q.bin","score.bin"):
            key="query" if name=="q.bin" else "score"
            expected=[h for slot in data["slots"] for h in slot[key]]
            check([sha256(v[i:i+3072]).hexdigest() for i in range(0,n,3072)]==expected,key)
        else:
            slot=data["slots"][int(name[1:3])]
            end=slot["n"]*512
            start=end-slot["width"]*512
            target=slot["key" if name[0]=="k" else "value"]
            check(not any(v[end:]) and target==dict(history=sha256(v[:start]).hexdigest(),
                  target=sha256(v[start:start+512]).hexdigest(),
                  draft=sha256(v[start+512:end]).hexdigest() if slot["width"]==2 else None),
                  "effective KV or tail")
        del v,buf
    return dict(rank=rank,physical=rank+2,manifest=data["capture31"],
                count=len(names),bytes=sum(r["size"] for r in doc["files"].values()))


def extract(ctx,owner,arm,rows):
    result=stream.extract(ctx,owner,arm,rows)
    result["captures"]=[]
    if result["complete"]:
        root=owner/("Aobs" if ctx.arm=="A" else "Bobs")
        for rank,rec in enumerate(result["ranks"]):
            frames=[x["logical_kv"]["pre"]["batch31"] for x in rec["layers"]]
            check([j for j,x in enumerate(frames) if "capture31" in x]==[0],"capture layer scope")
            result["captures"].append(verify_files(root,rank,ctx.rendered["tw_observe.py"],frames[0]))
    result["capture_complete"]=len(result["captures"])==4
    return result


def checked(job,owner):
    result=stream.checked(job,owner)
    result["ordered_exact"]=bool(result["ordered_exact"] and result["extra"]["probe"]["capture_complete"])
    return result


compare=stream.compare

if __name__=="__main__":
    me=sys.modules[__name__]
    if sys.argv[1:2]==["compare"]:
        check(len(sys.argv)==4 and digest(Path(pair.__file__))==live.PAIR,"comparison source")
        res=private(pair.compare,w=me)(*(json.loads(Path(p).read_bytes()) for p in sys.argv[2:]))
        print(json.dumps(res,sort_keys=True,allow_nan=False))
        if not res["comparable"]:
            raise SystemExit(2)
    else:
        private(split.main,audit=checked,prepare=prepare)(me)
