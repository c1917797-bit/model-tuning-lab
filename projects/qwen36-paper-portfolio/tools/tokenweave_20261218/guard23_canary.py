"""Single-device mechanism canary for the sealed Q64 guard.

guard23_canary.py plan --deploy DIR --manifest-sha256 SHA --module-sha256 SHA
Use the same arguments with run --physical N only inside an admitted single-NPU
job. Device isolation and selection belong to the launcher. No model is loaded.
"""
import argparse
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
from textwrap import indent
from types import ModuleType, SimpleNamespace as NS


MANIFEST="8730495af68be76e51d25af45156876e48ef7587d58e8193782782c2860b644c"
MODULE="6d0f6a53b28918d5c0804369dfc947c5c854e3a8e401683d3b3ce33bb5a0188c"
LAYOUT="023cc5e7df5aab47741e411c7199aceb5db3203cd8fd91e3d6fe0792358ae4fe"
ACCEPT=(20,896,0,20)
DENY=(18,896,0,18)
ORDER=(ACCEPT,DENY,ACCEPT)
TAIL=7
CHANNELS=(2,128)


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def sealed(path,pin):
    require(path.is_file() and not path.is_symlink(),"not a regular input")
    raw=path.read_bytes()
    require(sha256(raw).hexdigest()==pin,"input drift "+path.name)
    return raw


def load(deploy,manifest,module):
    deploy=Path(deploy)
    require(manifest==MANIFEST and module==MODULE and deploy.is_dir()
            and not deploy.is_symlink(),"unrecognized deployment")
    doc=json.loads(sealed(deploy/"LEAN_VARIANT.json",manifest))
    require(doc["guard23_layout"]==LAYOUT and doc["files"]["vtc22.py"]==module,
            "guard binding")
    for name,pin in doc["files"].items():
        require(Path(name).name==name,"file name")
        sealed(deploy/name,pin)
    # Execute only the exact pinned bytes in a private module. No package
    # installation, sys.path mutation or __pycache__ in the deployment.
    path=deploy/"vtc22.py"
    source=sealed(path,module)
    v=ModuleType("guard23_canary_runtime")
    v.__file__=str(path)
    exec(compile(source,str(path),"exec"),vars(v))
    require(list(map(tuple,doc["guard23_shapes"]))==sorted(v._VTC22_FULL48)
            and len(v._VTC22_FULL48)==25 and ACCEPT in v._VTC22_FULL48
            and DENY not in v._VTC22_FULL48 and len(v.LAYERS)==48,
            "unexpected qualification")
    return v


def mock_core(v,t):
    # The donor and metadata are synthetic. Reuse the four original merge
    # statements carried by the pinned module, including the native fallback.
    source="""class AscendGatedDeltaNetAttention:
    def forward(self):
        pass
    def _forward_core(self, meta, core_attn_out, core_attn_out_spec, core_attn_out_non_spec):
        self.calls += 1
        spec_sequence_masks = meta.spec_sequence_masks
        spec_token_indx = meta.spec_token_indx
        non_spec_token_indx = meta.non_spec_token_indx
        num_actual_tokens = meta.num_actual_tokens
        if spec_sequence_masks is not None and core_attn_out_non_spec is not None:
"""+indent(v.MERGE,"            ")+"""
        return core_attn_out
"""
    scope={"torch":t}
    exec(source,scope)
    donor=scope["AscendGatedDeltaNetAttention"]
    receiver=type("SyntheticReceiver",(),dict(forward=donor.forward,_forward_core=donor._forward_core))
    return donor,receiver,v.compile_core(source,"<synthetic_vtc23>",scope)


def exercise(v,t,device,verify):
    donor,receiver,compiled=mock_core(v,t)
    table={}
    for layer in v.LAYERS:
        obj=receiver()
        obj.prefix=f"model.layers.{layer}.gdn"
        obj.calls=0
        table[obj.prefix]=obj

    class Builder:
        num_spec=1
        def build(self,meta):
            return meta

    builder=Builder()
    ctx=NS(no_compile_layers=table)
    events=[]
    direct=[]

    def trace(*args,**kwargs):
        move=kwargs["_vtc22"]
        require(type(move) is v.Merge and move.verify is verify,"wrong merge")
        output=compiled(*args,**kwargs)
        require(move.direct and (move.flags is not None)==verify,"merge bypass")
        direct.append(args[0].prefix)
        return output

    def emit(event,**fields):
        events.append((event,fields))

    def run(job):
        s,p=job.shape[:2]
        n=s+p
        group=s//2
        meta=builder.build(NS(num_prefills=1,num_spec_decodes=group,num_decodes=0,
            spec_sequence_masks=t.tensor([True]*group+[False],device=device),
            spec_token_indx=t.arange(s,dtype=t.int64,device=device),
            non_spec_token_indx=t.arange(s,n,dtype=t.int64,device=device),
            num_spec_decode_tokens=s,num_prefill_tokens=p,num_actual_tokens=n))
        ctx.attn_metadata=dict.fromkeys(table,meta)
        # CPU concatenation gives an independent answer including unused tail.
        rng=t.Generator(device="cpu").manual_seed(411+len(events))
        def host(rows,lo,hi):
            return t.randint(lo,hi,(rows,*CHANNELS),generator=rng,dtype=t.int32,
                             device="cpu").to(t.bfloat16)
        a,b=host(s,-125,0),host(p,1,126)
        tail=t.full((TAIL,*CHANNELS),-211,dtype=t.bfloat16,device="cpu")
        truth=t.cat((a,b,tail))
        want=truth.to(device)
        spec,other=a.unsqueeze(0).to(device),b.unsqueeze(0).to(device)
        checks=[]
        for obj in table.values():
            # Reset each time so stale results cannot pass the next layer.
            out=t.full_like(want,-211)
            got=obj._forward_core(meta,out,spec,other)
            require(got is out and got.device==device,"output ownership")
            checks.append((got.view(t.int16)==want.view(t.int16)).all() &
                          t.isfinite(got[:n]).all())
        require(all(t.stack(checks).tolist()),"output or padding mismatch")
        require(t.equal(truth[:s].view(t.int16),spec[0].cpu().view(t.int16)) and
                t.equal(truth[s:n].view(t.int16),other[0].cpu().view(t.int16)), "mutated input")
        return len(checks)

    runner=NS(execute_model=run)
    v.bind(t,runner,table,donor,receiver,Builder,lambda:ctx,trace,emit,verify)
    result=[]
    for step,shape in enumerate(ORDER,1):
        s,p,_,_=shape
        amounts={str(i):2 for i in range(s//2)}
        drafts={k:[1] for k in amounts}
        amounts["context"]=p
        direct.clear()
        checks=runner.execute_model(NS(shape=shape,num_scheduled_tokens=amounts,
                                      scheduled_spec_decode_tokens=drafts))
        require(len(events)==step and checks==48 and
                all(x.calls==step for x in table.values()),"missing or repeated core call")
        event,row=events[-1]
        accept=shape==ACCEPT
        hits=list(v.LAYERS) if accept else []
        fallback={} if accept else {"unverified_shape":48}
        require(event=="mixed" and row["step"]==step and row["shape"]==list(shape)
                and row["scheduled"]==s+p and row["spec"]==s//2 and row["requests"]==s//2+1
                and row["readbacks"]==1 and row["calls"]==list(v.LAYERS)
                and row["hits"]==hits and dict(row["fallback"])==fallback
                and row["failed"]==[] and row["checked"]==(len(hits) if verify else 0)
                and direct==(list(table) if accept else []),"guard decision or receipt drift")
        result.append(dict(step=step,shape=row["shape"],direct=len(row["hits"]),fallback=dict(row["fallback"]),
                           guard_checks=row["checked"],independent_checks=checks,
                           readbacks=row["readbacks"],padding_rows=TAIL))
    return result


def launch(v,physical):
    require(physical in (2,3,4,5),"invalid physical NPU")
    import torch
    import torch_npu
    require(torch.npu.device_count()==1,"single visible NPU required")
    logical=torch.npu.current_device()
    value=ctypes.c_int32(-1)
    rc=ctypes.CDLL("libascendcl.so").aclrtGetPhyDevIdByLogicDevId(logical,ctypes.byref(value))
    require(rc==0 and value.value==physical,"wrong NPU mapping")
    device=torch.device("npu",logical)
    with torch.inference_mode():
        rows={key:exercise(v,torch,device,mode)
              for key,mode in (("verify",True),("measure",False))}
        torch.npu.synchronize()
    return dict(physical=physical,logical=logical,torch=str(torch.__version__),
                torch_npu=str(torch_npu.__version__),pid=os.getpid(),cases=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","run"))
    p.add_argument("--deploy",type=Path,required=True)
    p.add_argument("--manifest-sha256",required=True)
    p.add_argument("--module-sha256",required=True)
    p.add_argument("--physical",type=int)
    args=p.parse_args()
    if (args.action=="run")!=(args.physical is not None):
        p.error("run alone requires --physical")
    v=load(args.deploy,args.manifest_sha256,args.module_sha256)
    result=dict(scope="synthetic single-device guard mechanism",mock_receivers=True,
                mock_scheduler=True,model_loaded=False,formal=False,performance=False,
                live_model_numerical_pass=False,manifest_sha256=MANIFEST,module_sha256=MODULE,
                layout_sha256=LAYOUT,order=ORDER,channels=CHANNELS,synthetic_inputs=True,
                index_dtype="int64",payload_dtype="bfloat16",mock_gdn=True,
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                device_execution=args.action=="run")
    if result["device_execution"]:
        result.update(launch(v,args.physical),mechanism_passed=True)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
