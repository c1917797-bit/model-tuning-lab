"""Two native Q32 generations following different free worker appearance orders.

q32live28.py {plan,run,audit} {A,C} --helpers D/pressure02 --control FREE_A
--candidate FREE_C. For audit add --owner LIVE_NATIVE [--other OTHER_NATIVE].
Only MAIN runs run. Neither order feeds any prior choices to a model.
A and C label order sources. Both deployments are native Aobs.
"""
import argparse
import json
from pathlib import Path
import re
from types import SimpleNamespace as NS

import q32native27 as n
import geometry27 as geom
import place27 as evidence
import q64_audit as qa
from q32native27 import free,base,s,t,OBS,check,private,digest,sha,I,POS

HERE=Path(__file__).resolve().parent
FRAME="tw27-place.MM8MiZyb"
PARENT_PIN="ff1d55c64bac387f3c7fe05a6b88d3dc4589f4db2bb189652d44898203701db3"
PINS={"q32native27.py":"d057a68b9c16357187b97ca940529c9289d08078e6446f52f122282223d2a482",
      "geometry27.py":"631573df08b537d53b87494426f68ad352d154b4b3319d41ecb8c2fe9d0fd3a1",
      "place27.py":"0175ecc66d860bc4936996e8984b9457053ceb6d57c13b8b88a7e55fa18c0ecb",
      "tw27-place-plan.json":"fb38c4b6b84e6361904383b19b019dbaea3e5552aa02d014f18e318d4533745e",
      "tw27-place-audit.json":"0e205c3cde8b05d27dfdb2021f0dc3465a18058b72c1cf3e7a94a25cd7db9ca8"}
RECEIPTS={"tw27-na32.twKm5Pps":"21da2ebf1f6659002b9687877589a9b83bc94fc53ff5112da591f7d5ba43abf0",
          "tw27-nc32.9PYasCvV":"341396bd6621dd45c9f7a74d5c7b176be9f21506021fc6fd0ed3fec748c67d66",
          FRAME:"5ac6b4bfdbd403cf9bdfd14f1d69e4873e08976641eeeab1888d6480f8c0758d"}
SIDES=("A","C")
GEOMETRY={"A":(7700,20),"C":(574,62)}
START=32256
WIDTH={"norm_in":5120,"qkv":2560,"z":1536,"ba":24}

# Loaded into the independent observer only. The wrapper follows probe23_fx
# and state24_fx, scopes private_copy to one forward, and never edits a tensor.
EXTRA=r'''
from threading import get_ident as _thread28


def _fingerprint28(rows):
    return sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()


class _Tail28:
    def __init__(self,torch,layer,offset,total):
        self.t=torch
        self.offset=offset
        self.total=total
        self.pointers={layer.in_proj_qkvz.weight.data_ptr():"qkvz",
                       layer.in_proj_ba.weight.data_ptr():"ba"}
        _check21(len(self.pointers)==2,"aliased projection weights")
        self.heights={}
        self.values={}
        self.thread=_thread28()

    def gemm(self,op,*a,**kw):
        w=a[1] if len(a)>1 else kw["weight"]
        tag=self.pointers.get(w.data_ptr())
        if tag is None:
            return op(*a,**kw)
        t=self.t
        x=a[0] if a else kw["input"]
        m=len(x)
        width=4096 if tag=="qkvz" else 24
        _check21(_thread28()==self.thread and tag not in self.heights and
                 x.dtype==w.dtype==t.bfloat16 and tuple(x.shape)==(m,5120) and
                 tuple(w.shape)==(width,5120) and self.total<=m<=8064,"tail projection input")
        self.heights[tag]=m
        pos=slice(self.offset,self.offset+512)
        out=op(*a,**kw)
        _check21(out.dtype==t.bfloat16 and tuple(out.shape)==(m,width),"tail projection result")
        self.values[tag+"_input"]=x[pos].detach().clone()
        if tag=="qkvz":
            self.values["qkv"]=out[pos,:2560].detach().clone()
            self.values["z"]=out[pos,2560:].detach().clone()
        else:
            self.values["ba"]=out[pos].detach().clone()
        return out

    def reduce(self,op,*a,**kw):
        return op(*a,**kw)

    def invoke(self,call):
        from npugraph_ex._acl_concrete_graph.acl_graph import AclGraph
        from tw_capture import private_copy
        old=AclGraph.fx_run_eagerly
        @wraps(old)
        def run(graph,*a,**kw):
            if (self.thread==_thread28() and graph.config.get("force_eager") and
                    not kw.get("is_capturing") and not self.t.npu.is_current_stream_capturing()):
                return private_copy(graph.fx_forward,self)(*a,**kw)
            return old(graph,*a,**kw)
        AclGraph.fx_run_eagerly=run
        try:
            return call()
        finally:
            AclGraph.fx_run_eagerly=old

    def finish(self):
        _check21(set(self.heights)=={"qkvz","ba"},"missing layer zero projection")
        hashes={}
        for tag,value in self.values.items():
            x=value.cpu().contiguous()
            _check21(bool(self.t.isfinite(x).all()),"nonfinite row")
            hashes[tag]=sha256(memoryview(x.view(self.t.uint8).numpy()).cast("B")).hexdigest()
        self.values.clear()
        return dict(heights=self.heights,hashes=hashes)


_before28=register
def register():
    _before28()
    if not os.getenv("Q38_OBSERVE"):
        return
    import torch
    from tw_capture import sha,physical
    from vllm.distributed import get_tp_group
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    old=NPUModelRunner._model_forward
    if getattr(old,"_tail28",False):
        return
    _check21(os.environ["Q38_OBSERVE_LENGTH"]=="32768" and not os.getenv("Q38_WEAVE_DIR")
             and os.getenv("Q38_WAVE") and os.getenv("HCCL_DETERMINISTIC")=="true",
             "tail native only")
    keys={}
    folder=Path(os.environ["Q38_OBSERVE"]).parent/"q38_tail28"

    @wraps(old)
    def forward(self,*args,**kw):
        def call():
            return old(self,*args,**kw)
        b=self.input_batch
        ids=list(b.req_ids)
        if not ids or torch.npu.is_current_stream_capturing():
            return call()
        starts=[int(v) for v in b.num_computed_tokens_cpu[:len(ids)]]
        if 32256 not in starts:
            return call()
        q=self.query_start_loc.np
        layout=[]
        for i,rid in enumerate(ids):
            if rid not in keys:
                prompt=getattr(self.requests.get(rid),"prompt_token_ids",None)
                if prompt is None or len(prompt)!=32768:
                    return call()
                keys[rid]=digest(prompt)
            layout.append([keys[rid],starts[i],int(q[i+1]-q[i])])
        hits=[i for i,v in enumerate(layout) if v==[_PROMPT26,32256,512]]
        if not hits:
            return call()
        group=get_tp_group()
        rank=group.rank_in_group
        _check21(len(hits)==1 and group.world_size==4 and torch.npu.current_device()==rank
                 and physical(rank)==rank+2 and int(q[0])==0,"tail mapping")
        slot=hits[0]
        offset=int(q[slot])
        total=int(q[len(ids)])
        _check21(0<=offset and offset+512<=total<=8064,"tail layout")
        layers=getattr(self.model,"language_model",self.model).model.layers
        _check21(len(layers)==64,"decoder depth")
        frame=_Tail28(torch,layers[0].linear_attn,offset,total)
        result=frame.invoke(call)
        report=frame.finish()
        folder.mkdir(mode=0o700,parents=False,exist_ok=True)
        _check21(not folder.is_symlink() and not folder.stat().st_mode & 0o077,"tail directory")
        header=dict(rank=rank,logical=rank,physical=rank+2,source=sha(__file__),
                    length=32768,pid=os.getpid())
        report.update(header=header,layout=_fingerprint28(layout),row=offset,total=total,
                      slot=slot,layer=0,start=32256,count=512)
        with (folder/f"rank-{rank}.json").open("x",encoding="utf-8") as f:
            print(json.dumps(report,sort_keys=True),file=f)
        return result
    forward._tail28=True
    NPUModelRunner._model_forward=forward
'''


def render(prompt):
    body=free.render(prompt)+EXTRA.encode()
    compile(body,"<tw_observe.live28>","exec")
    return body


def sealed(path):
    listing=HERE/(path.name+".evidence")
    check(path.name in RECEIPTS and not listing.is_symlink() and
          digest(listing)==RECEIPTS[path.name],"free receipt")
    qa.check_list(path,listing,full=True)


def endpoints(scope,control,candidate):
    owner=scope/FRAME
    plan=HERE/"tw27-place-plan.json"
    cfg=evidence.load_plan(plan,PARENT_PIN)
    case=cfg["cases"][0]
    paths=[str(root/role/"client"/n.KEY/"request.json")
           for root,role in ((control,"Aobs"),(candidate,"Bobs"))]
    check(case["requests"]==paths and case["key"]==n.KEY=="request-20"
          and case["length"]==32768 and case["cached"]==16128,"placement sources")
    observed=evidence.audit(NS(plan=plan,pin=PARENT_PIN,out=owner/"results",receipt=RECEIPTS[FRAME]))
    check(evidence.identity(observed)==evidence.identity(json.loads((HERE/"tw27-place-audit.json").read_bytes()))
          and observed["summary"][n.KEY]["controls_stable"],"placement audit")
    rows=[]
    for i in range(4):
        path=owner/"results"/f"rank-{i}.jsonl"
        check(digest(path)==observed["worker_sha256"][path.name],"placement drift")
        row,=[x for x in map(json.loads,path.read_bytes().splitlines()[1:])
              if x["length"]==32768 and x["row"]["start"]==START]
        check(row["row"]==case["rows"][-1] and row["row"]["end"]==32768,"placement range")
        rows.append({k:{tag:row["hashes"][k+"."+tag] for tag in WIDTH} for k in SIDES})
    return rows,case


def install(ctx,source,side):
    obs=render(ctx.prompt)
    check(ctx.rendered["tw_observe.py"]==source.rendered["tw_observe.py"]==sha(free.render(ctx.prompt)),
          "free observer")
    ctx=t.attach(ctx,"A",obs)
    ctx.binding.update(source_order=side,order_origin="first worker appearance in free "+side,
                       observer=sha(obs),source_observer=source.rendered["tw_observe.py"],
                       place_pin=PARENT_PIN,place_owner=FRAME,receipts=RECEIPTS,live_sources=PINS)
    return ctx


def setup(opt):
    for k,h in {**s.PINS,**n.PINS,**PINS}.items():
        check(digest(HERE/k)==h,"source drift "+k)
    scope=opt.helpers.parent.parent
    check(opt.control.parent==opt.candidate.parent==scope and opt.control!=opt.candidate,"scope")
    side=opt.order
    owner,role=(opt.control,"Aobs") if side=="A" else (opt.candidate,"Bobs")
    sealed(owner)
    refs,case=endpoints(scope,opt.control,opt.candidate)
    source,data=n.reopen(opt.helpers,owner,role)
    detail,arm,rows=data
    check(role=="Aobs" or detail["coverage"]["prior_complete"],"coverage")
    ctx=free.setup(opt.helpers,"Aobs")
    check(ctx.scope==scope and ctx.prompts==source.prompts and ctx.prompt==source.prompt
          and base.q64.sha_env(ctx.env)==ctx.env_sha==source.env_sha,"service binding")
    blocks=geom.blocks(arm,ctx.prompt)["blocks"]
    check([dict(start=x["start"],q=x["q"],offset=x["begin_row"],total=x["total"],step=x["step"],
                slot=x["slot"]) for x in blocks]==case["chunks"][side],"reference chunks")
    ctx=n.configure(ctx,arm["layout"],arm["summary"],source.rendered)
    return install(ctx,source,side),arm,rows,refs


expected=private(n.NATIVE.expected,__file__=__file__)
inspect=private(n.NATIVE.inspect,expected=expected)


def validate(record,head,block,layout,ref):
    row=block["begin_row"]
    total=block["total"]
    h=record["heights"]
    check(record["header"]==head and record["layer"]==0 and set(h)=={"ba","qkvz"} and
          all(type(v) is int and total<=v<=8064 for v in h.values()),"rank or height")
    check((record["row"],record["total"],record["start"],record["count"],record["slot"])==
          (row,total,START,512,block["slot"]) and row+512<=total and
          record["layout"]==sha(json.dumps([r[:3] for r in layout],separators=(",",":")).encode()),
          "layout/sample mismatch")
    hashes=record["hashes"]
    check(set(hashes)=={"qkvz_input","ba_input","qkv","z","ba"} and
          all(re.fullmatch("[0-9a-f]{64}",v) for v in hashes.values()),"row SHA")
    return {side:{k:v==ref[side]["norm_in" if k.endswith("_input") else k]
                  for k,v in hashes.items()} for side in SIDES}


def live(ctx,arm,owner,refs,side):
    root=owner/"Aobs"
    block=geom.blocks(arm,ctx.prompt)["blocks"][-1]
    check(block["start"]==START and block["q"]==512,"terminal chunk not reproduced")
    layout=arm["layout"][block["step"]-1]
    directory=root/"q38_tail28"
    paths=[directory/f"rank-{i}.json" for i in range(4)]
    check(not directory.is_symlink() and set(directory.iterdir())==set(paths),"worker inventory")
    records=[]
    for i,path in enumerate(paths):
        samp=root/"q38_observe"/f"sample-{i}.jsonl"
        raw=t.w.blob(samp)
        check(sha(raw)==arm["summary"]["trace_sha256"][samp.name],"sampler drift")
        header=json.loads(raw.splitlines()[0])
        check(header["source"]==ctx.rendered["tw_observe.py"] and header["rank"]==i,
              "sampler identity")
        wire=t.w.blob(path)
        doc=json.loads(wire)
        match=validate(doc,header,block,layout,refs[i])
        records.append(dict(rank=i,sha256=sha(wire),matches=match,heights=doc["heights"],
                            hashes=doc["hashes"]))
    heights=records[0]["heights"]
    check(all(r["heights"]==heights for r in records),"rank height drift")
    return dict(block=block,heights=heights,padding={k:h-block["total"] for k,h in heights.items()},
                ranks=records,expected_layout=(block["total"],block["begin_row"])==GEOMETRY[side],
                endpoint={k:all(all(r["matches"][k].values()) for r in records) for k in SIDES})


def reopen(opt):
    ctx,source,srows,refs=setup(opt)
    check(opt.owner.parent==ctx.scope and opt.owner.name not in RECEIPTS,"separate owner")
    arm=inspect(ctx,opt.owner)
    rows,summary=free.read_trace(ctx,opt.owner,arm)
    _,ids=n.read_sse(opt.owner/"Aobs"/"client"/n.KEY,s.Q32)
    check(ids==arm["rows"][I]["ids"],"independent SSE")
    obs=live(ctx,arm,opt.owner,refs,opt.order)
    pair=n.comparison(arm,source,rows,srows)
    gates=dict(pair["gates"],admission=arm["first"]==arm["dispatched"]==ctx.keys[2:],
               terminal_layout=obs["expected_layout"],endpoint=obs["endpoint"][opt.order])
    return dict(source_order=opt.order,binding=ctx.binding,service=arm["summary"],target=n.KEY,
                observed=obs,trace=summary,vs_source=pair,gates=gates,replay_exact=all(gates.values()),
                free_admission=False,native_only=True,diagnostic_only=True,formal=False,
                numerical_gate_passed=False,causal_attribution=False),arm,rows


def audit(opt):
    result,arm,rows=reopen(opt)
    if opt.other:
        check(opt.other!=opt.owner,"reuse")
        previous,x,rx=reopen(NS(**dict(vars(opt),order="A" if opt.order=="C" else "C",owner=opt.other)))
        first,second=(x,arm) if opt.order=="C" else (arm,x)
        one,two=(rx,rows) if opt.order=="C" else (rows,rx)
        result.update(native_orders=n.comparison(first,second,one,two),
                      other_owner=opt.other.name,other_observed=previous["observed"],
                      other_gates=previous["gates"],both_exact=previous["replay_exact"] and result["replay_exact"])
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    cli.add_argument("order",choices=SIDES)
    for name in ("helpers","control","candidate","owner","other"):
        cli.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True),
                         required=name in ("helpers","control","candidate"))
    opt=cli.parse_args()
    check(bool(opt.owner)==(opt.action=="audit") and (not opt.other or opt.owner),"audit owners")
    if opt.action=="audit":
        result=audit(opt)
    else:
        ctx,_,_,_=setup(opt)
        if opt.action=="run":
            private(base.run,expected=expected)(ctx,"Aobs")
            raise SystemExit(0)
        plan,_=expected(ctx,Path("/plan/Aobs"),"Aobs",1)
        result=dict(role="Aobs",order=opt.order,binding=ctx.binding,env=plan["plugin_env"],
                    plugins=plan["plugin_hashes"],launcher=plan["launcher_sha"],simultaneous=True,
                    native_only=True,diagnostic_only=True,formal=False)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if opt.action=="audit" and not result.get("both_exact",result["replay_exact"]):
        raise SystemExit(2)
