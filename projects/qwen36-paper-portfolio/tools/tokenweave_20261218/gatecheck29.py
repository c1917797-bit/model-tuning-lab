"""Step 824 Q32 GateUp check for split29 P/Z. MAIN launches services only.

Observe the first 63 genuine main-model GateUp operators. The model always
receives the original result. After the forward, call the identical operator
on each saved activation and one temporary ND weight. No model replay, no
fresh sampling and no performance credit. Never infer a fused or missed op.
"""
import json
import sys
import split29 as split
import witness29 as ws
from witness29 import STEP, OUTPUT, ROW, SLOT, STARTS, LENGTHS, d, w, check, digest, HERE, review

PINS={**d.PINS,
      "dispatch26.py":"e90b824f6edda31cb2b4d2d4ebe929746c9a3bfc981f11330393f3c37a96cf9d",
      "witness29.py":"17eeed9443fa9b42a5fe8a014b18d71c0137971faa9466076602e79b975d2296",
      "split29.py":"b8d3e924e70ec40a9e343e942a86f32e691f1ccba36b1900d660452afdd4e9f2"}

_PROBE=r"""
_GATE29=(8704,5120)
_COUNT29=63

class _Projections26:
    def __init__(self,t,runner,report,group):
        import torch_npu
        self.t,self.npu,self.report=t,torch_npu,report
        self.height=report["padded"]
        self.stream=t.npu.current_stream()
        self.device=t.device("npu",t.npu.current_device())
        self.mapping={}
        self.values=[]
        self.layers=getattr(runner.model,"language_model",runner.model).model.layers
        _check21(len(self.layers)==_COUNT29+1 and 25<=self.height<=32,"stack geometry")
        for i,layer in enumerate(self.layers):
            p=layer.mlp.gate_up_proj.weight
            self.weight(p,29 if i<_COUNT29 else 2)
            self.mapping[p.data_ptr()]=i
        _check21(len(self.mapping)==len(self.layers),"GateUp aliases")
        report.update(gate29=[],observed29=[],post_forward29=False)

    def weight(self,w,fmt):
        _check21(w.dtype==self.t.bfloat16 and tuple(w.shape)==_GATE29 and
                 w.device==self.device and w.is_contiguous() and w.storage_offset()==0
                 and self.npu.get_npu_format(w)==fmt,"gate weight")

    def matrix(self,x,width):
        _check21(tuple(x.shape)==(self.height,width) and x.device==self.device
                 and x.dtype==self.t.bfloat16 and x.is_contiguous()
                 and self.t.npu.current_stream()==self.stream,"activation ABI")
        return (int(self.npu.get_npu_format(x)),tuple(x.stride()))

    def snapshot(self,x,width):
        spec=self.matrix(x,width)
        z=x.detach().clone()
        _check21(self.matrix(z,width)==spec and z.data_ptr()!=x.data_ptr(),"clone ABI")
        return z

    def gemm(self,op,*args,**kw):
        point=None
        try:
            weight=args[1] if len(args)>1 else kw["weight"]
            layer=self.mapping.get(weight.data_ptr())
            if layer is not None and layer<_COUNT29:
                self.report["observed29"].append(layer)
                _check21(layer==len(self.values),"GateUp order")
                self.weight(weight,29)
                raw=self.t.ops.vllm.unquantized_gemm
                _check21(op is raw or op is raw.default,"wrong operator")
                names=("input","weight","bias")
                _check21(len(args)<=3 and set(kw)<=set(names[len(args):])
                         and (args[2] if len(args)==3 else kw.get("bias")) is None,"GateUp ABI")
                x=args[0] if args else kw["input"]
                point=(layer,op,len(args),tuple(kw),weight.data_ptr(),self.snapshot(x,_GATE29[1]))
        except Exception as exc:
            _error26(self.report,"gate_input",exc)
        y=op(*args,**kw)
        if point is not None:
            try:
                self.values.append((*point,self.snapshot(y,_GATE29[0])))
            except Exception as exc:
                _error26(self.report,"gate_output",exc)
        return y

    def reduce(self,op,*args,**kw):
        return op(*args,**kw)

    def one(self,layer,op,argc,keys,ptr,x,y):
        t=self.t
        weight=self.layers[layer].mlp.gate_up_proj.weight
        self.weight(weight,29)
        _check21(weight.data_ptr()==ptr and t.npu.current_stream()==self.stream,"weight changed")
        before=x.cpu().contiguous()
        nd=self.npu.npu_format_cast(weight.detach(),2)
        self.weight(nd,2)
        _check21(nd.data_ptr()!=ptr,"weight alias")
        values=(x,nd,None)
        lookup=dict(zip(("input","weight","bias"),values))
        trial=op(*values[:argc],**{k:lookup[k] for k in keys})
        _check21(self.matrix(trial,_GATE29[0])==self.matrix(y,_GATE29[0]),"output ABI")
        left,right=y.cpu().contiguous(),trial.cpu().contiguous()
        _check21(t.equal(before.view(t.int16),x.cpu().contiguous().view(t.int16))
                 and all(bool(t.isfinite(v).all()) for v in (before,left,right)),"activation drift")
        self.weight(weight,29)
        delta=left.view(t.int16)!=right.view(t.int16)
        counts=delta.sum(1).tolist()
        first=None
        if any(counts):
            i=next(i for i,v in enumerate(counts) if v)
            first=[i,int(delta[i].nonzero()[0,0])]
        def digest29(v):
            return _digest22(v.reshape(-1),t)["sha256"]
        return dict(layer=layer,height=len(x),weight_formats=[29,2],dtype="bfloat16",
                    op="packet" if op is t.ops.vllm.unquantized_gemm else "default",
                    input=digest29(before),nz=digest29(left),nd=digest29(right),
                    input_unchanged=True,counts=counts,first=first)

    def finish(self):
        _check21(len(self.values)==_COUNT29 and self.report["observed29"]==list(range(_COUNT29))
                 and not self.report["errors"],"missing true GateUp")
        self.report["post_forward29"]=True
        # The CPU reads fence each shadow GEMM. All references to its ND
        # weight go out of scope before the next layer is materialized.
        for point in self.values:
            self.report["gate29"].append(self.one(*point))
        self.values.clear()


"""


def render(obs):
    for name,pin in PINS.items():
        check(digest(HERE/name)==pin,"source drift "+name)
    check(obs.count(b"_PACK28_SRC=")==1,"NZ main-model arm required")
    patch=w.free21.patch
    site=patch(obs,w.sha(obs),[
        ("trace26=_commit26(point26,results))",
         "trace26=_commit26(point26,results),gatecheck29=_take26(serial))")])
    source=w.blob(HERE/"dispatch26_probe.py")
    old=source[source.index(b"class _Projections26:"):source.index(b"def _attach_wrapper26(")]
    body=patch(source,PINS["dispatch26_probe.py"],[
        ("if serial!=823:","if serial!=824:"),
        ('cells["serial"].cell_contents!=822','cells["serial"].cell_contents!=823'),
        ('active=(report["lengths"]==[2]*12+[1]',
         'active=(report["lengths"]==[2]*12+[1]\n'
         '                        and [int(b.num_computed_tokens_cpu[i]) for i in range(13)]==_STARTS29\n'
         '                        and cells["known"].cell_contents.get(b.req_ids[11])==_PROMPT26'),
        (old.decode(),_PROBE)])
    data=f"\n_CONTEXT26={d.CONTEXT!r}\n_ACL26={d.ACL!r}\n_STARTS29={STARTS!r}\n"
    result=site+data.encode()+body
    compile(result,"<tw_observe.gatecheck29>","exec")
    return result


def valid_record(v,i,height):
    if not (v["layer"]==i and v["height"]==height and v["weight_formats"]==[29,2]
            and v["dtype"]=="bfloat16" and v["op"] in ("packet","default")
            and v["input_unchanged"] is True and all(review.valid(v[k]) for k in ("input","nz","nd"))):
        return False
    counts=v["counts"]
    first=v["first"]
    if not (len(counts)==height and all(type(x) is int and 0<=x<=8704 for x in counts)):
        return False
    if not any(counts):
        return first is None and v["nz"]==v["nd"]
    return (v["nz"]!=v["nd"] and isinstance(first,list) and len(first)==2
            and all(type(x) is int for x in first)
            and first[0]==next(j for j,x in enumerate(counts) if x)
            and 0<=first[1]<=8704-counts[first[0]])


def verify(report,tokens,positions):
    info=d.verify(report,tokens,positions)
    if report is None:
        return dict(info,complete=False,exact=False,layers=[])
    observed=report.get("observed29",[])
    cells=report.get("gate29",[])
    h=info["padded"]
    complete=(info["device_bound"] and not info["errors"] and info["fx_functions"]>0
              and info["stream_capture"] is False and info["context"]["mode"]=="NONE"
              and not info["context"]["capturing"] and 25<=h<=32
              and report.get("post_forward29") is True
              and observed==list(range(63)) and len(cells)==63
              and all(valid_record(v,i,h) for i,v in enumerate(cells)))
    info.pop("projection_complete")
    return dict(info,observed=observed,layers=cells,complete=bool(complete),
                exact=bool(complete and all(v["first"] is None for v in cells)))


def extract(ctx,owner,arm,rows):
    check(ctx.binding["pack_applied"] and len(rows)==512 and len(ctx.prompts)==34 and
          d.OBS.fc.KEYS[22]=="request-20" and ctx.prompt==d.OBS.token_hash(ctx.prompts[22]),
          "packed request-20")
    root=owner/("Aobs" if ctx.arm=="A" else "Bobs")/"q38_observe"
    focus=rows[OUTPUT-1:OUTPUT+1]
    result=dict(step=STEP,slot=SLOT,positions=[506,507],rows=[ROW,ROW+1],geometry_match=False,
                device_bound=False,complete=False,exact=False,focus=focus,ranks=[],
                first_difference=None,formal=False,causal_attribution=False)
    for rank in range(4):
        path=root/f"sample-{rank}.jsonl"
        raw=w.blob(path)
        check(w.sha(raw)==arm["summary"]["trace_sha256"][path.name],"sampler binding")
        frames=[json.loads(line) for line in raw.splitlines()[1:]]
        check(all((x["step"],x["rank"])==(i,rank) and (i==STEP or x["gatecheck29"] is None)
                  for i,x in enumerate(frames,1)),"scope leakage")
        if len(frames)<STEP:
            return result
        frame=frames[STEP-1]
        if rank==0:
            geometry=frame["rows"]
            if ([x[1:] for x in geometry]!=[[a,n,n-1] for a,n in zip(STARTS,LENGTHS)]
                or geometry[SLOT][0]!=ctx.prompt or frame["trace26"]["previous"]!=505
                or any((x["position"],x["step"],x["slot"],x["flat"])!=(OUTPUT+i,STEP,SLOT,ROW+i)
                       for i,x in enumerate(focus))):
                return result
            prompts={d.OBS.token_hash(x):i for i,x in enumerate(ctx.prompts)}
            tokens,positions=d.device_expected(frame,prompts,arm["rows"])
            result.update(geometry_match=True,inputs_sha256=ws._hash([
                [(x["rows"],x["results"]) for x in frames[:STEP-1]],geometry,tokens,positions]))
        check(frame["rows"]==geometry,"rank geometry")
        result["ranks"].append(verify(frame["gatecheck29"],tokens,positions))
    ranks=result["ranks"]
    result.update(device_bound=all(x["device_bound"] for x in ranks),
                  complete=all(x["complete"] for x in ranks) and len({x["padded"] for x in ranks})==1)
    if result["complete"]:
        all_cells=[(i,r,ranks[r]["layers"][i]) for i in range(63) for r in range(4)]
        changes=[dict(layer=i,rank=r,row=v["first"][0],column=v["first"][1])
                 for i,r,v in all_cells if v["first"] is not None]
        result.update(exact=not changes,first_difference=changes[0] if changes else None,
                      changed_layers_by_rank=len(changes),
                      compared_scalars=252*ranks[0]["padded"]*8704,
                      different_scalars=sum(sum(v["counts"]) for _,_,v in all_cells),
                      target_differences=[sum(v["counts"][j] for _,_,v in all_cells) for j in (22,23)])
    return result


def checked_audit(job,owner):
    result=split.audit(job,owner)
    probe=result["extra"]["probe"]
    result["reference_exact"]=result["ordered_exact"]
    result["ordered_exact"]=bool(result["reference_exact"] and probe["complete"] and probe["exact"])
    return result


if __name__=="__main__":
    split.private(split.main,audit=checked_audit)(sys.modules[__name__])
