"""Static ALT layout screen on the TP4 TokenWeave projection chain.

Parent trace and timing protocol: internal28/held28, with two independently
named layout policies. C and Z are the control and treatment slots of the
existing paired runner. Neither slot is an installed-service baseline.

Use the internal28_owner.sh environment, invoking this file with torchrun.
Plan:  chain32.py CAPTURE --base g --layout gdqo
Run:   same arguments plus --out NEW_OWNER/results --pin PLAN_SHA
Audit: chain32.py CAPTURE NEW_OWNER/results --base g --layout gdqo --pin PLAN_SHA
Holdout: replace CAPTURE by HOLDOUT and append --screen SCREEN_OWNER/results
to the three commands. No new kernels or replay of BA, attention or GDN.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import held28 as held
from held28 import HERE,Proxy,check,identity,instantiate,m,parent,runner,sha,xy,z

PINS={**held.PINS,
      "held28.py":"fe2241bc4a8e4a0531c8b48697af5e2b980517450623db1b7181f02cd5177320",
      "held28_owner.sh":"b048e489592baa4eab9c77a37b5d6ed473920eaaf7122b5990035dd8a0d2d2a1",
      "capture28.py":"85813e91bc303307705f2fc03e796bcafdf0a53e540164fcd568edbb06b0ef57"}
KEYS={"g":"wup","d":"wd","q":"wq","o":"wo"}
MODES=("c","g","gd","gdq","gdqo")
ARMS=("C","Z")


def sources():
    check(z.MODE=="Z" and z.ARMS==ARMS,"export Q38_TILE28=Z before importing")
    check(all(sha(HERE/k)==v for k,v in PINS.items()) and
          Path(__file__).resolve()==HERE/"chain32.py" and
          Path(held.__file__).resolve()==HERE/"held28.py","chain32 input sources")
    return {**PINS,"chain32.py":sha(__file__)}


def choices(base,layout):
    check(base in MODES and layout in MODES and MODES.index(base)<MODES.index(layout),
          "expected increasing static layout policies")
    return {"C":base,"Z":layout}


def spec(src,policies):
    check(set(src)==set(KEYS.values()) and all(type(v) is int and v in (2,29) for v in src.values()),
          "unsupported capture format")
    formats={arm:{k:29 if letter in name else src[k] for letter,k in KEYS.items()}
             for arm,name in policies.items()}
    changed=[k for k in KEYS.values() if formats["C"][k]!=formats["Z"][k]]
    check(changed,"no incremental layout change at this frame")
    return dict(captured=src,actual=formats,changes=changed,
                packed=[k for k in KEYS.values() if formats["Z"][k]!=src[k]])


def metadata(root,frames,policies):
    table={}
    for f in frames:
        key=str(f["step"])
        check(key not in table and len(f["metadata"])==4,"capture coverage")
        entry=[]
        expected=runner.tw_inputs.shapes(f["rows"],f["layer"])
        for r,pin in enumerate(f["metadata"]):
            path=root/held.capture.PLUGIN/f"rank-{r}"/(key+".json")
            check(not path.is_symlink(),"linked manifest")
            body=path.read_bytes()
            check(sha256(body).hexdigest()==pin,"layout manifest drift")
            desc=json.loads(body)
            check((desc["step"],desc["rank"],desc["physical"],desc["layer"])==
                  (f["step"],r,r+2,f["layer"]),"capture rank")
            raw=desc["tensors"]
            check(all(raw[k]["shape"]==expected[k] for k in KEYS.values()),"capture matrix shape")
            entry.append(spec({k:raw[k]["fmt"] for k in KEYS.values()},policies))
        table[key]=entry
    return table


def configure(prev,geom,formats,policies,origin):
    check(prev["arms"]==list(ARMS) and prev["variants"]==held.VARIANTS and
          prev["parent_core_sha256"]==held.VARIANTS["C"] and prev["allow_internal_format"]
          and prev["threshold_both_clocks_ms"]==m.screen.MIN_MS==0.261
          and prev["gate"]==dict(wins=7,positive_median_by_order=True,no_regular_peak_growth=True)
          and prev["order"]==[z.sequence(i) for i in range(14)]
          and (m.BURST,m.WARM,m.N,len(m.replay.ALL_FIELDS),len(m.FIELDS))==(6,2,14,11,3),
          "parent clock or numerical protocol")
    libs=sources()
    cfg=dict(prev,stage="chain32",policies=policies,formats_by_step_rank=formats,
             sources={**prev["sources"],**libs},screen=origin,independent_capture=origin is not None,
             geometry=[list(g) for g in geom],layout_parent_pin=prev["pin"],
             ba_logical=True,ba_executed=False,online_policy_changed=False,
             setup_outside_burst=True,paired_residency=True,layouts={},
             arm_roles={"C":"control","Z":"candidate"},format_variant="static_native_BF16")
    cfg.pop("pin")
    cfg["variants"]={arm:identity([prev["parent_core_sha256"],libs,name]) for arm,name in policies.items()}
    for n,old in prev["layouts"].items():
        cut={k:v for k,v in old["C"].items() if k!="weight"}
        check(cut=={k:v for k,v in old["Z"].items() if k!="weight"}
              and cut["mismatches"]==0 and cut["delta"]==0,"different parent geometry")
        cfg["layouts"][n]={arm:dict(cut,policy=name) for arm,name in policies.items()}
    cfg["pin"]=identity(cfg)
    return cfg


def prepare(root,base="g",layout="gdqo",screen=None,rank=None):
    policies=choices(base,layout)
    sources()
    if screen is None:
        prev,frames=parent.plan(root,rank)
        geom,inputs,origin=held.SCREEN,runner.tw_inputs,None
        check(prev["plan_sha"]==xy.base.CAPTURE,"screen identity")
    else:
        # Re-open original captures, rebuild the screen policy and validate
        # the completed four-rank evidence. No tuning on holdout samples.
        original=root.parent.parent/"q38tw-frame03.RBT4Om1Z"/"candidate"
        check(root.resolve()!=original.resolve(),"screen used as holdout")
        initial,_,_,_=prepare(original,base,layout,None,rank)
        result=review(screen,initial)
        check(result["eligible_for_holdout"]=={"Z":True},"screen did not clear")
        origin=dict(pin=initial["pin"],ranks_sha256=result["ranks_sha256"])
        prev,frames,geom,inputs,_=held.prepare(root,rank)
        check(prev["independent_capture"] and prev["plan_sha"]!=initial["plan_sha"],"holdout identity")
    check(len(frames)==4 and [(f["step"],f["layer"],f["rows"]) for f in frames]==geom,
          "geometry binding")
    fmts=metadata(root,frames,policies)
    return configure(prev,geom,fmts,policies,origin),frames,geom,inputs


def plan(root,base="g",layout="gdqo",screen=None):
    return prepare(root,base,layout,screen)[:2]


def pack(t,npu,d,entries,expected,shapes):
    """Make at most one private NZ copy per ND matrix, before timing.
    Keep the real capture untouched, sharing an identical layout across arms.
    """
    fmt=lambda x:int(npu.get_npu_format(x))
    src={k:fmt(d[k]) for k in KEYS.values()}
    check(src==expected["captured"],"device capture format")
    for k in KEYS.values():
        w=d[k]
        check(w.dtype==t.bfloat16 and w.device==d["x"].device and list(w.shape)==shapes[k]
              and all(entries[a][0][k] is w for a in ARMS),"weight source")
        if k not in expected["packed"]:
            continue
        check(src[k]==2 and w.is_contiguous(),"expected contiguous ND")
        nz=npu.npu_format_cast(w,29)
        check(fmt(nz)==29 and nz.shape==w.shape and nz.dtype==w.dtype and nz.device==w.device
              and nz.data_ptr()!=w.data_ptr(),"inactive conversion")
        restored=npu.npu_format_cast(nz,2)
        check(fmt(restored)==2 and restored.shape==w.shape and restored.dtype==w.dtype
              and t.equal(restored.view(t.int16),w.view(t.int16)),"BF16 weight drift")
        del restored
        for arm in ARMS:
            if expected["actual"][arm][k]==29:
                entries[arm][0][k]=nz
    actual={a:{k:fmt(entries[a][0][k]) for k in KEYS.values()} for a in ARMS}
    changes=[k for k in KEYS.values() if entries["C"][0][k] is not entries["Z"][0][k]]
    check(actual==expected["actual"] and changes==expected["changes"],"layout bypass")
    return dict(captured=src,actual=actual,changes=changes,packed=expected["packed"])


def kernels(cfg,geom,step,rank,receipt):
    """Reuse the original C schedule and order on both sides."""
    def programs(layout):
        flows,pins,route=m.j.programs(layout)
        cuts=cfg["layouts"][str(layout["rows_examined"])]
        check(pins["C"]==cfg["parent_core_sha256"] and all(
              cuts[a]["order_sha256"]==layout["order_sha256"] and
              cuts[a]["logical"]==route["logical"] and cuts[a]["pieces"]==layout["pieces"]
              for a in ARMS),"control flow or inverse map")
        return {a:flows["C"] for a in ARMS},cfg["variants"],cuts
    fields=Proxy(xy,layout=held.layout_for(geom))
    original=instantiate(m.bind,xy=fields,programs=programs)
    expected=cfg["formats_by_step_rank"][str(step)][rank]
    layer,n=next((i,n) for s,i,n in geom if s==step)
    shapes=runner.tw_inputs.shapes(n,layer)
    def bind(t,dist,d,stream,norm):
        import torch_npu as npu
        check(not receipt and len(d["x"])==n,"binding order")
        t.npu.config.allow_internal_format=True
        result=original(t,dist,d,stream,norm)
        initial=int(t.npu.memory_allocated())
        receipt["formats"]=pack(t,npu,d,result[3],expected,shapes)
        t.npu.synchronize()
        receipt.update(prepared_bytes=int(t.npu.memory_allocated())-initial,
                       logical_copy_bytes=sum(d[k].numel()*d[k].element_size() for k in expected["packed"]),
                       rank=rank,physical=rank+2,roundtrips=len(expected["packed"]))
        return result
    def trace(t,flow,args,d,cut):
        import torch_npu as npu
        arm=next(a for a in ARMS if cfg["policies"][a]==cut["policy"])
        bound={k:args[0][k] for k in KEYS.values()}
        check({k:int(npu.get_npu_format(x)) for k,x in bound.items()}==expected["actual"][arm],
              "trace format")
        return m.trace(t,flow,args,dict(d,**bound),cut)
    return (instantiate(parent.preflight,bind=bind,trace=trace),
            instantiate(parent.measure,bind=bind))


def session(cfg,frames,geom,rank):
    class Session(m.g.Session):
        __iter__=instantiate(m.g.Session.__iter__,FRAMES=geom)
        def execute(self,t,dist,d,stream,norm):
            step,_,n=geom[self.index%4]
            check(self.index<8 and len(d["x"])==n and self.passed==min(4,self.index),"frame order")
            info={}
            pre,time=kernels(cfg,geom,step,rank,info)
            call=instantiate(m.g.Session.execute,FRAMES=geom,preflight=pre,measure=time)
            row=call(self,t,dist,d,stream,norm)
            row["chain32"]=info
            self.index+=1
            return row
    obj=Session.__new__(Session)
    obj.cfg,obj.frames,obj.passed,obj.index=cfg,frames,0,0
    return obj


def run(root,out,pin,base="g",layout="gdqo",screen=None):
    rank=int(os.environ["RANK"])
    check(rank in range(4),"rank")
    cfg,frames,geom,inputs=prepare(root,base,layout,screen,rank)
    check(cfg["pin"]==pin,"plan changed")
    obj=session(cfg,frames,geom,rank)
    def configure_worker(path,r):
        check(path==root and r==rank,"worker identity")
        return cfg,obj
    def load(*a,**kw):
        import torch
        torch.npu.config.allow_internal_format=True
        return inputs.load(*a,**kw)
    instantiate(runner.run,plan=configure_worker,tw_inputs=Proxy(inputs,load=load),
                test_frame=obj.execute)(root,out,pin)


def review(out,cfg):
    """Revalidate both passes and all four owners against the immutable plan."""
    check(cfg["pin"]==identity({k:v for k,v in cfg.items() if k!="pin"}),"invalid plan digest")
    geom=[tuple(x) for x in cfg["geometry"]]
    check(len(geom)==4 and cfg["arms"]==list(ARMS),"chain geometry")
    runner.tw_inputs.private(out)
    check((out.parent/"exit_code").read_text().strip()=="0","owner exit")
    paths=[out/f"rank-{r}.json" for r in range(4)]
    check(set(out.iterdir())==set(paths) and all(f.is_file() and not f.is_symlink() for f in paths),
          "four rank files required")
    reports=[]
    hashes=[]
    memory=[]
    for r,path in enumerate(paths):
        body=path.read_bytes()
        hashes.append(sha256(body).hexdigest())
        report=json.loads(body)
        check(report["config"]==cfg and report["rank"]==r and report["physical"]==r+2 and
              len(report["frames"])==8,"incomplete rank or wrong chain")
        reports.append(report)
        for i,(step,layer,n) in enumerate(geom*2):
            row=report["frames"][i]
            check((row["step"],row["layer"],row["rows"])==(step,layer,n),"wrong frame")
            measured=row["chain32"]
            s=cfg["formats_by_step_rank"][str(step)][r]
            shapes=runner.tw_inputs.shapes(n,layer)
            copies=sum(2*shapes[k][0]*shapes[k][1] for k in s["packed"])
            check(measured["formats"]==s==spec(s["captured"],cfg["policies"]) and
                  (measured["rank"],measured["physical"])==(r,r+2) and
                  measured["roundtrips"]==len(s["packed"]) and measured["logical_copy_bytes"]==copies
                  and type(measured["prepared_bytes"]) is int and measured["prepared_bytes"]>=0,
                  "device layout or storage mismatch")
            memory.append(dict(step=step,phase=row["phase"],**measured))
            if i<4:
                layout=cfg["layouts"][str(n)]
                expected=dict(step=step,layer=layer,rows=n,phase="untimed_validation",trace={},samples=[],
                              calls={a:m.schedule(layout[a]) for a in ARMS},complete=True,
                              full={a:[] for a in ARMS},layout=layout,variants=cfg["variants"],
                              chain32=measured)
                check(row==expected,"missing or rejected numerical preflight")
    frames=[z.summarize(cfg,g,[r["frames"][i+4] for r in reports]) for i,g in enumerate(geom)]
    passed=all(row["clear"]["Z"] for row in frames)
    count=len(frames)*len(ARMS)*4
    counts=(count*len(m.replay.ALL_FIELDS),count*len(m.FIELDS)*m.BURST,count*len(m.FIELDS)*m.N)
    check(counts==(352,576,1344),"coverage count")
    is_hold=cfg["independent_capture"]
    return dict(config=cfg,ranks_sha256=hashes,frames=frames,active_layouts=memory,
                preflight_bf16_checks=counts[0],retained_bf16_checks=counts[1],
                timed_tail_bf16_checks=counts[2],exact_chain_checks=sum(counts),
                eligible_for_holdout={"Z":passed and not is_hold},holdout_complete=is_hold,
                holdout_passed=passed if is_hold else None,
                passed_frames=sum(row["clear"]["Z"] for row in frames),
                comparison=cfg["policies"]["Z"]+"_vs_"+cfg["policies"]["C"],
                q64_measured=False,formal=False,model_claim=False,online_policy_changed=False)


def audit(root,out,pin,base="g",layout="gdqo",screen=None):
    cfg,_=plan(root,base,layout,screen)
    check(cfg["pin"]==pin,"plan changed")
    return review(out,cfg)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("results",type=Path,nargs="?")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--base",choices=MODES,default="g")
    parser.add_argument("--layout",choices=MODES,default="gdqo")
    parser.add_argument("--screen",type=Path)
    args=parser.parse_args()
    opts=(args.base,args.layout,args.screen)
    if args.out:
        check(args.pin and not args.results,"run requires a frozen plan")
        run(args.candidate,args.out,args.pin,*opts)
        return
    check(bool(args.results)==bool(args.pin),"audit requires a frozen plan")
    doc=(audit(args.candidate,args.results,args.pin,*opts) if args.results else
         plan(args.candidate,*opts)[0])
    print(json.dumps(doc,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
