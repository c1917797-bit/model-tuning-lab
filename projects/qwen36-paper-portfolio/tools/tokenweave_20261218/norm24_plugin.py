"""Generate a fresh Q32 weave-plugin deployment from a pinned tw22stack.

python3 -B norm24_plugin.py build TW22STACK DEST --route {ba,full,both}
python3 -B norm24_plugin.py check TW22STACK DEST --route {ba,full,both}
python3 -B norm24_plugin.py coverage TW22STACK DEST --route both --reports OWNER LIVE VTC

Only the projection plugin and its independent audit change. Never alter
vLLM, the installed Ascend package, native GDN, VTC or the existing deployment.
The reviewed 0.30 FX graph has 47 QKVZ+BA and 16 QKV consumers after Layer 0.
Runtime opaque tokens guard this contract. No retry through a stateful layer.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType

PARENT = "1224d5a8e12d7d57caa1e02688a137cf4f5190c732a678c7cc7bedb6c7c3a1f9"
REVIEWED_FX_RANK0 = "37c55251094b99be503158db088253a851386feb4c988f301f17778696a1709a"
COVERAGE = "5a92ed2a9d703891aa7a68c85611062672d7d1e823eda7f5a76ef9f54a74cfb3"
MANIFEST = "LEAN_VARIANT.json"
COUNTS = {"ba":(47,0), "full":(0,16), "both":(47,16)}


def need(condition,message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def read(path,pin=None):
    need(path.is_file() and not path.is_symlink(),"invalid file "+str(path))
    data = path.read_bytes()
    need(pin is None or digest(data)==pin,"source drift "+str(path))
    return data


def edit(data,name,changes):
    text = data.decode()
    for old,new in changes:
        need(text.count(old)==1,"anchor "+name+" "+old)
        text = text.replace(old,new)
    compile(text,name,"exec")
    return text.encode()


def projection(data):
    return edit(data,"tw_lean.py",[
        ('            if packed_out and key == "res2":',
         '''            if key == "norm2" and d.get("route24")=="full":
                # Last layer still restores res2 normally. Preserve QKV's
                # main-read fence even if no verification read will follow.
                release_on_origin()
                out[key] = ResidualPieces(tuple(piece[name] for piece in pending),
                                          stream,order,k)
                continue
            if packed_out and key == "res2":'''),
        ('                out[key] = t.index_select(packed, 0, inv)',
         '''                out[key] = (packed if key=="norm2" and d.get("route24")=="ba"
                            else t.index_select(packed, 0, inv))''')])


MARKER = '''class _Norm24:
    # No payload, data pointer, shape or tensor conversions. Only the exact
    # matching invocation(s) of the private GEMM proxy can consume this.
    __slots__=()
    def __bool__(self):
        raise RuntimeError("norm24 used as a value")


'''
MAP = '''        gdn=(i+1)%4!=3
        check(gdn==hasattr(nxt,"linear_attn") and
              q.weight.shape[0]==(4096 if gdn else 3584),"norm24 layer kind")
        route="ba" if gdn else "full"
        if ROUTE24 not in (route,"both"):
            route=None
        ba=None
        if route=="ba":
            mod=nxt.linear_attn
            weight=mod.in_proj_ba.weight
            check(mod.gqa_interleaved_layout is False and tuple(weight.shape)==(24,5120)
                  and weight.dtype==q.weight.dtype and weight.device==q.weight.device
                  and getattr(mod.in_proj_ba,"bias",None) is None,"norm24 BA layout")
            ba=weight.data_ptr()
        result[o.weight.data_ptr()]=(i,up.data_ptr(),down.data_ptr(),q.weight,route,ba)
    targets=[item[5] for item in result.values() if item[4]=="ba"]
    check(len(set(targets))==len(targets)==BA24 and
          sum(item[4]=="full" for item in result.values())==FULL24 and
          not set(targets).intersection(set(result)|{item[3].data_ptr() for item in result.values()}),
          "norm24 layer map")'''

BA = '''        if self.phase=="ba24":
            check(self.route24=="ba" and x is self.normalized and ptr==self.ba_ptr
                  and self.packed24 is not None,"norm24 BA consumer")
            packed=self.t.nn.functional.linear(self.packed24,w)
            logical=self.t.index_select(packed,0,self.order[1])
            if self.verify:
                # Independent original vLLM op with the original logical
                # AddNorm output, not the packed candidate's own input.
                expected=op(self.native,*args[1:],**kw)
                t=self.t
                check(expected.dtype==logical.dtype==t.bfloat16 and
                      expected.shape==logical.shape==(self.n,24),"norm24 BA ABI")
                self.ba_flags.append(((logical.view(t.int16)==expected.view(t.int16)) &
                                      t.isfinite(logical)).all())
            self.native=self.packed24=self.normalized=None
            self.phase=None
            self.ba_count+=1
            self.done.append(self.layer)
            return logical
        if type(x) is _Norm24:
            check(self.phase=="next" and x is self.normalized,"norm24 unknown consumer")
        if self.phase is None:
            check(ptr not in self.ba_targets,"norm24 extra BA")
            if ptr not in self.mapping:'''


def live(data,route):
    ba,full = COUNTS[route]
    return edit(data,"tw_live.py",[
        ("class _AltResidual:",f"ROUTE24={route!r}\nBA24={ba}\nFULL24={full}\n\n"+MARKER+"class _AltResidual:"),
        ("        result[o.weight.data_ptr()]=(i,up.data_ptr(),down.data_ptr(),q.weight)",MAP),
        ("        self.inputs=[]",'''        self.inputs=[]
        self.ba_targets=frozenset(v[5] for v in mapping.values() if v[4]=="ba")
        self.ba_flags=[]
        self.ba_count=self.full_count=0
        self.packed24=None'''),
        ('        if self.phase is None:\n            if ptr not in self.mapping:',BA),
        ('            self.layer,self.up,self.down,q=self.mapping[ptr]',
         '            self.layer,self.up,self.down,q,self.route24,self.ba_ptr=self.mapping[ptr]'),
        ('            self.d=dict(x=x,wo=w,wq=q)',
         '            self.d=dict(x=x,wo=w,wq=q,route24=self.route24)'),
        ('        check(self.phase=="next" and ptr==self.qptr and x.data_ptr()==self.normalized,"next projection")',
         '''        check(self.phase=="next" and ptr==self.qptr and
              (x is self.normalized if self.route24 else x.data_ptr()==self.normalized),
              "next projection")'''),
        ('            self.compare(self.q,op(self.native,*args[1:],**kw))\n            self.native=None',
         '''            self.compare(self.q,op(self.native,*args[1:],**kw))
            if self.route24!="ba":
                self.native=None'''),
        ('        self.phase=None\n        self.done.append(self.layer)\n        q,self.q=self.q,None',
         '''        if self.route24=="ba":
            self.phase="ba24"
        else:
            if self.route24=="full":
                self.full_count+=1
            self.phase=None
            self.normalized=None
            self.done.append(self.layer)
        q,self.q=self.q,None'''),
        ('            self.compare(out["norm2"],self.native)',
         '''            if self.route24=="ba":
                self.compare(t.index_select(out["norm2"],0,self.order[1]),self.native)
            elif self.route24=="full":
                self.compare(flow.logical_residual(t,out["norm2"],self.stream,self.order,self.k),self.native)
            else:
                self.compare(out["norm2"],self.native)'''),
        ('        self.normalized=out["norm2"].data_ptr()\n        self.phase="next"',
         '''        self.phase="next"
        if self.route24:
            self.normalized=_Norm24()
            if self.route24=="ba":
                self.packed24=out["norm2"]
            return self.normalized,None,residual
        self.normalized=out["norm2"].data_ptr()'''),
        ('            return ans\n        finally:\n            cls.fx_run_eagerly=old',
         '''            check(self.ba_count==BA24 and self.full_count==FULL24
                  and len(self.ba_flags)==(BA24 if self.verify else 0)
                  and self.packed24 is None and self.normalized is None,"norm24 coverage")
            return ans
        finally:
            cls.fx_run_eagerly=old'''),
        ('        number+=1\n        if verify:', '''        number+=1
        counts24=dict(ba_calls=block.ba_count,full_calls=block.full_count,route24=ROUTE24)
        if verify:
            ba_status=torch.stack(block.ba_flags).tolist() if block.ba_flags else []
            ba_failed=[i for i,v in enumerate(ba_status) if not v]'''),
        ('failed=failed,input_checks=len(inputs),input_failed=input_failed)),file=fp)',
         '''failed=failed,input_checks=len(inputs),input_failed=input_failed,
                                  ba_checks=len(ba_status),ba_failed=ba_failed,**counts24)),file=fp)'''),
        ('bool(failed or input_failed)','bool(failed or input_failed or ba_failed)'),
        ('k=k,calls=len(block.done))),file=fp)','k=k,calls=len(block.done),**counts24)),file=fp)')])


def audit(data,route):
    ba,full=COUNTS[route]
    return edit(data,"audit_live.py",[
        ('            if verify:\n                require(r["checks"]==189 and r["failed"]==[],"mismatch")',
         f'''            require(r["ba_calls"]=={ba} and r["full_calls"]=={full}
                    and r["route24"]=={route!r},"norm24 missing consumers")
            if verify:
                require(r["checks"]==189 and r["failed"]==[],"mismatch")
                require(r["input_checks"]==189 and r["input_failed"]==[]
                        and r["ba_checks"]=={ba} and r["ba_failed"]==[],"norm24 mismatch")'''),
        ('                true_same_input_check=verify,formal=False,pins=pins)',
         f'''                true_same_input_check=verify,formal=False,pins=pins,
                route24={route!r}, ba_checks=len(expected)*{ba}*4 if verify else 0,
                actual_input_checks=len(expected)*189*4 if verify else 0)''')])


def render(parent,route):
    parent=Path(parent)
    need(parent.is_dir() and not parent.is_symlink() and route in COUNTS,"parent or route")
    doc=json.loads(read(parent/MANIFEST,PARENT))
    files={name:read(parent/name,pin) for name,pin in doc["files"].items()}
    files["tw_live.py"]=live(files["tw_live.py"],route)
    files["tw_lean.py"]=projection(files["tw_lean.py"])
    files["audit_live.py"]=audit(files["audit_live.py"],route)
    doc.update(norm24_base=PARENT,route24=route,reviewed_fx_rank0=REVIEWED_FX_RANK0,
               norm24_builder=digest(read(Path(__file__)).replace(b"\r\n",b"\n")),
               files={name:digest(data) for name,data in files.items()})
    files[MANIFEST]=(json.dumps(doc,sort_keys=True,indent=2)+"\n").encode()
    return files


def deploy(parent,target,route,create=False):
    target=Path(target)
    need(Path(parent).resolve() not in target.resolve().parents and
         target.resolve()!=Path(parent).resolve(),"independent target required")
    files=render(parent,route)
    if create:
        target.mkdir(mode=0o700)
        for name,data in files.items():
            with (target/name).open("xb") as f:
                f.write(data)
    need(target.is_dir() and not target.is_symlink(),"invalid target")
    for path in target.iterdir():
        need(path.is_file() and not path.is_symlink() and (path.name in files or
             path.suffix.lower() not in {".py",".sh",".pyc",".pyd",".so",".pth",".zip"}),
             "unexpected import "+path.name)
    for name,data in files.items():
        need(read(target/name)==data,"deployment drift "+name)
    return dict(manifest_sha256=digest(files[MANIFEST]),**json.loads(files[MANIFEST]))


def coverage(doc,owner,projection_json,vtc_json):
    helper=Path(__file__).with_name("vtc22_coverage.py")
    mod=ModuleType("norm24_coverage")
    exec(compile(read(helper,COVERAGE),str(helper),"exec"),vars(mod))
    mod.SITE={k:doc["files"][k] for k in mod.SITE}
    mod.REASONS|={"capture","no_builder","stale","layout"}
    result=mod.inspect(owner,projection_json,vtc_json)
    p=json.loads(read(Path(projection_json)))
    route=doc["route24"]
    ba,full=COUNTS[route]
    verify=p["mode"]=="verify"
    steps=p["eligible_steps"] if verify else 1
    need(p["route24"]==route and p["ba_checks"]==(steps*ba*4 if verify else 0)
         and p["actual_input_checks"]==(steps*189*4 if verify else 0),"report counts")
    for rank in range(4):
        trace=Path(owner)/"candidate"/"q38_weave"/f"rank-{rank}.jsonl"
        rows=[json.loads(line) for line in read(trace).splitlines()[1:]]
        need(len(rows)==steps,"trace count")
        for r in rows:
            need(r["route24"]==route and r["ba_calls"]==ba and r["full_calls"]==full
                 and (not verify or (r["ba_checks"]==ba and r["ba_failed"]==[]
                      and r["input_checks"]==189 and r["input_failed"]==[])),"consumer proof")
    return dict(result,route24=route,ba_checks=p["ba_checks"],
                actual_input_checks=p["actual_input_checks"],consumer_trace_steps_per_rank=steps)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("build","check","coverage"))
    p.add_argument("parent",type=Path)
    p.add_argument("target",type=Path)
    p.add_argument("--route",choices=COUNTS,required=True)
    p.add_argument("--reports",nargs=3,type=Path)
    a=p.parse_args()
    if (a.action=="coverage")!=bool(a.reports):
        p.error("coverage requires --reports OWNER LIVE VTC")
    doc=deploy(a.parent,a.target,a.route,a.action=="build")
    if a.reports:
        doc=coverage(doc,*a.reports)
    print(json.dumps(doc,sort_keys=True,allow_nan=False))
