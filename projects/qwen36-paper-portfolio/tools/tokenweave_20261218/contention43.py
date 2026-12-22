"""S43 TP4 contention control on the frozen Q32 projection chain.

C/E run join25.C with S38 resident weights. D/F wait for each real AR
and AddNorm immediately on main, retaining the original consumer waits.
E/F alone record event intervals. No dummy output, stored AR substitution,
kernel change, state replay, serving or claimed performance improvement.
Use contention43_owner.sh for plan, MAIN run, and post-exit audit.
"""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from types import ModuleType, SimpleNamespace

import chain32 as base
import overlap26 as o
import select37
from chain32 import HERE, Proxy, check, identity, instantiate, m, sha, xy


HOME = Path(__file__).resolve().parent
PINS = {
    "chain32.py":"c8ba333f12383807ed4500c1d7a700e4dbc27f40f8bab023b9b61b260926d8a2",
    "select37.py":"789d5800618ab756c385071e702cd3b35c29a7d213c7bff04325f76c8f8bde19",
    "overlap26.py":"c6a6f3958beebc8cfc0fcf9890c13c169c40a65230d6f0c3ba730de085e0466f",
}
TOL = 0.002
RECORD = ("o","q","main","ops","comm","waits","extra","done")
POLICIES = {"C":"goz","D":"goz_serial"}
WAIT_INDEX = (3,5,7,9,10,11)
EXTRA_INDEX = (0,1,2,4,6,8)


def programs(layout):
    flows,pins,route = m.j.programs(layout)
    raw = Path(flows["A"].__file__).read_bytes()
    check(sha256(raw).hexdigest()==xy.LEAN, "parent changed")
    start = '            if packed_out and key == "res2":'
    ctrl = m.edit(raw.decode(),start,m.MERGE+start)
    check(sha256(ctrl.encode()).hexdigest()==pins["C"], "control schedule drift")
    anchor = '                h["done"] = record()\n'
    # Dedent after the communication context, without popping done or
    # retiring any producer. Both original acquire loops stay unchanged.
    body = m.edit(ctrl,anchor,anchor+'''        if stream is not None:
            main.wait_event(h["done"])
''')
    serial = ModuleType("serial43")
    vars(serial).update(route=route,scatter=m.screen.scatter)
    exec(compile(body,"<serial43>","exec"),vars(serial))
    control=flows["C"]
    check(serial.reference is control.reference is xy.base.control
          and serial.RESTORE==control.RESTORE=="select"
          and route["logical"]==layout["logical"]
          and route["selector_sha"]==layout["order_sha256"],"layout or reference")
    return {"C":control,"D":serial},dict(C=pins["C"],D=sha256(body.encode()).hexdigest())


class Timeline(o.Timeline):
    """Preserve overlap26's FFN and communication clocks. Add O/Q, waits, end."""
    def __init__(self,t,d,pieces,stream,count):
        super().__init__(t,d,pieces,stream,count)
        def event():
            return t.npu.Event(enable_timing=True)
        self.edges=[[(event(),event()) for _ in range(6)] for _ in range(count)]
        self.waits=[[(event(),event()) for _ in range(12)] for _ in range(count)]
        self.ends=[event() for _ in range(count)]
        self.sizes=list(pieces)
        self.done=[]

    def wrap(self,fn):
        def watch(t,*args):
            npu=t.npu
            main=npu.current_stream()
            i=len(self.done)
            seen=[]
            calls=[]
            def wait(event):
                check(npu.current_stream()==main and len(seen)<12,"wait stream")
                a,b=self.waits[i][len(seen)]
                seen.append(event)
                a.record()
                main.wait_event(event)
                b.record()
            proxy=Proxy(main,wait_event=wait)
            def current():
                active=npu.current_stream()
                return proxy if active==main else active
            def linear(x,w):
                if w is self.d["wo"] or w is self.d["wq"]:
                    a,b=self.edges[i][len(calls)]
                    calls.append(("o" if w is self.d["wo"] else "q",len(x),npu.current_stream()==main))
                    a.record()
                    y=t.nn.functional.linear(x,w)
                    b.record()
                    return y
                return t.nn.functional.linear(x,w)
            view=Proxy(t,npu=Proxy(npu,current_stream=current),
                       nn=SimpleNamespace(functional=SimpleNamespace(linear=linear)))
            out=fn(view,*args)
            self.ends[i].record()
            check(calls==[(key,n,True) for key in ("o","q") for n in self.sizes],
                  "O or Q shape, order or stream")
            check(len(seen) in (6,12) and len({id(e) for e in seen})==6 and
                  (len(seen)==6 or all(seen[a] is seen[b] for a,b in zip(EXTRA_INDEX,WAIT_INDEX))),
                  "wrong immediate wait dependency")
            self.done.append(len(seen))
            return out
        return super().wrap(watch)

    def finish(self):
        rows=super().finish()
        check(len(rows)==len(self.done),"missing timeline")
        for i,row in enumerate(rows):
            z=self.origin[i]
            def interval(events):
                return [z.elapsed_time(e) for e in events]
            matrix=[interval(pair) for pair in self.edges[i]]
            observed=[interval(pair) for pair in self.waits[i][:self.done[i]]]
            extra=[observed[j] for j in EXTRA_INDEX] if len(observed)==12 else []
            consumed=[observed[j] for j in WAIT_INDEX] if extra else observed
            row.update(o=matrix[:3],q=matrix[3:],waits=consumed,extra=extra,
                       done=z.elapsed_time(self.ends[i]))
        return rows


def validate(row,arm):
    check(arm in o.OBS and set(row)==set(RECORD),"S43 timeline fields")
    # overlap26.F delayed AR1.2. Both S43 arms keep E's launch order.
    o.validate(row,"E")
    serial=arm=="F"
    check(all(len(row[k])==n and all(len(v)==2 for v in row[k])
              for k,n in (("o",3),("q",3),("waits",6),("extra",6 if serial else 0))),
          "wait or edge count")
    intervals=[]
    for i,op in enumerate(row["o"]):
        intervals.append(op)
        if serial:
            intervals.append(row["extra"][i])
    for i in range(3):
        intervals.extend([row["waits"][i],*row["main"][3*i:3*i+3]])
        if serial:
            intervals.append(row["extra"][3+i])
    for i in range(3):
        intervals.extend([row["waits"][i+3],row["q"][i]])
    ticks=[v for part in intervals for v in part]+[row["done"]]
    check(all(type(x) in (float,int) and isfinite(x) and 0<=x<5e5 for x in ticks)
          and all(y>=x-TOL for x,y in zip(ticks,ticks[1:]))
          and all(y>x for x,y in row["o"]+row["q"]),"main event order")
    producers=row["o"]+row["main"][2::3]
    for i,(start,ar,norm) in enumerate(row["comm"]):
        check(start+TOL>=producers[i][1] and start<ar<norm
              and norm<=row["waits"][i][1]+TOL,"collective dependency")
        if serial:
            check(norm<=row["extra"][i][1]+TOL,"immediate wait before completion")


def engine():
    """Private S37 chain with one shared resident copy per selected weight."""
    for mod in (base,select37,o):
        path=Path(mod.__file__)
        check(path.resolve()==HERE/path.name and not path.is_symlink() and
              sha(path)==PINS[path.name],"wrong parent "+path.name)
    check(base.z.MODE=="Z" and o.ARMS==("C","D","E","F") and o.OBS==("E","F"),
          "S38 layout and 4-arm protocol required")
    lib=ModuleType("contention43_chain")
    lib.__file__=str(HERE/"chain32.py")
    lib.weights=select37.weights
    source=select37.render("chain",Path(lib.__file__).read_bytes()).decode()
    source=m.edit(source,'entries["C"][0][k] is not entries["Z"][0][k]',
                  'entries["C"][0][k] is not entries["D"][0][k]')
    exec(compile(source,lib.__file__,"exec"),vars(lib))
    original_spec,configure=lib.spec,lib.configure

    def spec(src,policies,width):
        check(policies==POLICIES,"wrong control")
        result=original_spec(src,dict(C="c",Z="goz"),width)
        packed=result["actual"]["Z"]
        result.update(actual={a:dict(packed) for a in POLICIES},changes=[])
        return result

    def build(prev,geom,formats,policies,origin):
        check(origin is None and geom==base.held.SCREEN and policies==POLICIES,"only sealed Q32 screen")
        cfg=configure(prev,geom,formats,policies,origin)
        pins=None
        for n,by_arm in cfg["layouts"].items():
            layout={k:v for k,v in by_arm["C"].items() if k!="policy"}
            _,actual=programs(layout)
            check(actual["C"]==cfg["parent_core_sha256"]!=actual["D"]
                  and (pins is None or actual==pins),"projection sources")
            pins=actual
            cfg["layouts"][n]=layout
        cfg["sources"].update({f:sha(HOME/f) for f in ("contention43.py","contention43_owner.sh")})
        cfg.update(stage="contention43",parent_plan=cfg.pop("pin"),variants=pins,
                   arms=list(o.ARMS),controls=["C","D"],instrumented={"E":"C","F":"D"},
                   arm_roles={"C":"overlap","D":"serial","E":"observed overlap","F":"observed serial"},
                   order=[o.order(i) for i in range(o.N)],collectives=list(o.STAGES),
                   waits_per_call={"C":6,"D":12,"E":6,"F":12},
                   inner_timing_events=list(o.OBS),timeline_fields=list(RECORD),
                   same_weights=True,ar_pieces=6,stored_outputs_used_for_inference=False)
        cfg["pin"]=identity(cfg)
        return cfg

    def choices(control,treatment):
        check((control,treatment)==("goz","serial"),"fixed S43 policy")
        return dict(POLICIES)
    lib.spec,lib.configure,lib.choices=spec,build,choices
    lib.pack=instantiate(lib.pack,ARMS=tuple(POLICIES))
    lib.kernels=lambda *args: kernels(lib,*args)
    return lib


def kernels(lib,cfg,geom,step,rank,receipt):
    layer,n=next((i,n) for s,i,n in geom if s==step)
    layout=cfg["layouts"][str(n)]
    expected=cfg["formats_by_step_rank"][str(step)][rank]
    active={}
    def variants(original):
        check(original["order_sha256"]==layout["order_sha256"] and original["pieces"]==layout["pieces"],
              "real selector mismatch")
        flows,pins=programs(layout)
        check(pins==cfg["variants"],"source drift")
        return flows,pins,{a:layout for a in POLICIES}
    original=instantiate(m.bind,xy=Proxy(xy,layout=base.held.layout_for(geom)),programs=variants)
    def bind(t,dist,d,stream,norm):
        import torch_npu as npu
        check(not receipt and len(d["x"])==n and stream!=t.npu.current_stream(),"binding order or stream")
        t.npu.config.allow_internal_format=True
        flows,pins,_,entries,accept=original(t,dist,d,stream,norm)
        before=int(t.npu.memory_allocated())
        shapes=base.runner.tw_inputs.shapes(n,layer)
        receipt["formats"]=lib.pack(t,npu,d,entries,expected,shapes)
        active.update(w1=d["w1"],w2=d["w2"])
        for k in lib.KEYS.values():
            check(entries["C"][0][k] is entries["D"][0][k],"resident identity")
            active[k]=entries["C"][0][k]
        t.npu.synchronize()
        receipt.update(prepared_bytes=int(t.npu.memory_allocated())-before,
                       logical_copy_bytes=sum(d[k].numel()*d[k].element_size() for k in expected["packed"]),
                       rank=rank,physical=rank+2,roundtrips=len(expected["packed"]))
        return flows,pins,{a:(args,accept) for a,args in entries.items()},layout

    def preflight(t,dist,d,stream,norm):
        flows,pins,entries,cut=bind(t,dist,d,stream,norm)
        record=dict(phase="untimed_validation",layout=cut,variants=pins,full={},calls={},trace={},samples=[])
        for arm in o.ARMS:
            key=cfg["instrumented"].get(arm,arm)
            flow=flows[key]
            args,accept=entries[key]
            if arm in o.OBS:
                events=Timeline(t,active,cut["pieces"],stream,1)
                flow=Proxy(flow,compute=events.wrap(flow.compute))
            bad,calls=m.trace(t,flow,args,dict(d,**active),cut)
            record["full"][arm]=bad
            record["calls"][arm]=calls
            if not accept(bad):
                return record
            if arm in o.OBS:
                validate(events.finish()[0],arm)
        record["complete"]=True
        return record

    def timing(t,d,pieces,stream,count):
        return Timeline(t,active,pieces,stream,count)
    return preflight,instantiate(o.measure,bind=bind,Timeline=timing)


def review(out,cfg):
    """Validate all ranks, events, hot and retained numerical checks before analysis."""
    check(cfg["pin"]==identity({k:v for k,v in cfg.items() if k!="pin"}) and
          cfg["stage"]=="contention43" and cfg["geometry"]==[list(x) for x in base.held.SCREEN],
          "wrong S43 plan")
    base.runner.tw_inputs.private(out)
    check((out.parent/"exit_code").read_text().strip()=="0","owner exit")
    paths=[out/f"rank-{r}.json" for r in range(4)]
    check(set(out.iterdir())==set(paths) and all(f.is_file() and not f.is_symlink() for f in paths),
          "rank inventory")
    reports=[]
    hashes=[]
    for rank,path in enumerate(paths):
        body=path.read_bytes()
        hashes.append(sha256(body).hexdigest())
        rec=json.loads(body)
        check(rec["config"]==cfg and (rec["rank"],rec["physical"])==(rank,rank+2)
              and len(rec["frames"])==8,"incomplete rank or wrong chain")
        for i,(step,layer,n) in enumerate(base.held.SCREEN*2):
            row=rec["frames"][i]
            check((row["step"],row["layer"],row["rows"])==(step,layer,n),"wrong frame")
            memory=row["chain32"]
            fmt=cfg["formats_by_step_rank"][str(step)][rank]
            shapes=base.runner.tw_inputs.shapes(n,layer)
            copies=sum(2*shapes[k][0]*shapes[k][1] for k in fmt["packed"])
            check(memory["formats"]==fmt and fmt["actual"]["C"]==fmt["actual"]["D"]
                  and (memory["rank"],memory["physical"])==(rank,rank+2)
                  and memory["logical_copy_bytes"]==copies and memory["roundtrips"]==len(fmt["packed"])
                  and type(memory["prepared_bytes"]) is int and memory["prepared_bytes"]>=0,
                  "layout or storage mismatch")
            if i<4:
                cut=cfg["layouts"][str(n)]
                expected=dict(step=step,layer=layer,rows=n,phase="untimed_validation",trace={},samples=[],
                              calls={a:m.schedule(cut) for a in o.ARMS},complete=True,
                              full={a:[] for a in o.ARMS},layout=cut,variants=cfg["variants"],chain32=memory)
                check(row==expected,"missing or rejected numerical preflight")
        reports.append(rec)
    summarize=instantiate(o.summarize,validate=validate)
    frames=[]
    for i,geom in enumerate(base.held.SCREEN):
        rows=[rec["frames"][4+i] for rec in reports]
        summary=summarize(cfg,geom,rows)
        for row in rows:
            for values in [row["trace"]]+[sample["values"] for sample in row["samples"]]:
                for arm in o.OBS:
                    v=values[arm]
                    check(sum(t["done"] for t in v["timeline"])<=v["burst_ms"]+0.02,
                          "burst boundary")
        summary["serial_clears_control_gate"]=m.j.worth(summary["pairs"]["D_vs_C"])
        frames.append(summary)
    return dict(config=cfg,ranks_sha256=hashes,frames=frames,exact_chain_checks=4544,
                preflight_bf16_checks=704,retained_bf16_checks=1152,timed_tail_bf16_checks=2688,
                measured_rank_repetitions_per_frame_arm=288,stored_output_substitution=False,
                diagnostic_only=True,eligible_for_holdout=False,formal=False,q64_measured=False,
                model_claim=False,online_policy_changed=False)


def plan(root):
    return engine().plan(root,"goz","serial")[0]


def audit(root,out,pin):
    cfg=plan(root)
    check(cfg["pin"]==pin,"plan changed")
    return review(out,cfg)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("results",type=Path,nargs="?")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--pin")
    args=parser.parse_args()
    if args.out:
        check(args.pin and not args.results,"run requires frozen plan")
        engine().run(args.candidate,args.out,args.pin,"goz","serial")
        return
    check(bool(args.results)==bool(args.pin),"audit requires frozen plan")
    doc=audit(args.candidate,args.results,args.pin) if args.results else plan(args.candidate)
    print(json.dumps(doc,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
