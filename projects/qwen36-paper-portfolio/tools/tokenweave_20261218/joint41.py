"""TP4 TokenWeave / ALT screen for two independent GEMM and AR granularities.

Use joint41_owner.sh for sealed Q32 screen and held-out captures. Both arms
use the S38 selective weight policy on the same captured activations. C is
the old join25.C implementation with S38 weights. Z additionally batches
the last two O GEMMs (o), optionally also GateUp and SwiGLU (ou). All K
dimensions, six original SUMs, ALT residual edges, BA order and Q pieces
are unchanged. Twelve zones per piece prevent a contiguous input slice.
No custom kernel, model service, attention, BA execution or state credit.
"""
import argparse
from hashlib import sha256
import inspect
import json
from pathlib import Path
from types import ModuleType

import chain32 as base
import select37
from chain32 import HERE, Proxy, check, identity, m, sha, xy


HOME = Path(__file__).resolve().parent
POLICY = "789d5800618ab756c385071e702cd3b35c29a7d213c7bff04325f76c8f8bde19"
PARENT = "c8ba333f12383807ed4500c1d7a700e4dbc27f40f8bab023b9b61b260926d8a2"
MIX = "dce957fb4cd58a34a1266dbb67606e0d66980df0b68b765f0140fda2eb54f279"
MODES = ("o", "ou")

# The producer references held by enqueue() keep both disjoint views
# alive until acquire() has submitted the original main-stream waits.
TAIL_O = '''        x = t.index_select(d["x"], 0, idx[k:])
        both = linear(x, d["wo"])
        del x
        for i in (1, 2):
            length = len(selectors[i])
            if packed_in:
                r = edge.chunks[i]
            else:
                r = t.index_select(d["res"], 0, selectors[i])
            a = both.narrow(0, (i-1)*k, length)
            enqueue(i, "1", a, r)
            del a, r
        del both
'''

# The two AddNorm results have distinct storage. Account for cat in the
# measured code, not in preparation. Down and its AR still issue by piece.
TAIL_UP = '''        left, right = acquire(1), acquire(2)
        pair = t.cat((left["value"], right["value"]), dim=0)
        up = linear(pair, d["wup"])
        del pair
        activation = t.ops.npu.npu_swiglu(up)
        del up
        for i in (1, 2):
            part = activation.narrow(0, (i-1)*k, len(selectors[i]))
            a = linear(part, d["wd"])
            enqueue(i, "2", a, pending[i]["residual"])
            del a, part
        del activation, left, right
'''


def source(text, mode):
    """Only alter the three-piece path. Never narrow the logical x tail."""
    check(mode in MODES, "unknown joint policy")
    text = m.edit(text, "        for i, select in enumerate(selectors):\n"
                  '            x = t.index_select(d["x"], 0, select)',
                  "        for i, select in enumerate(selectors[:1]):\n"
                  '            x = t.index_select(d["x"], 0, select)')
    step = "        for i in range(3):\n            h = acquire(i)"
    text = m.edit(text, "            del a, r\n"+step,
                  "            del a, r\n"+TAIL_O+step.replace("range(3)", "range(1)" if mode=="ou" else "range(3)"))
    if mode == "ou":
        end = "            del a\n        for i, select in enumerate(selectors):"
        text = m.edit(text, end, "            del a\n"+TAIL_UP+"        for i, select in enumerate(selectors):")
    return text


def programs(layout, mode):
    original, pins, route = m.j.programs(layout)
    raw = Path(original["A"].__file__).read_bytes()
    check(sha256(raw).hexdigest()==xy.LEAN, "parent changed")
    start = '            if packed_out and key == "res2":'
    ctrl = m.edit(raw.decode(), start, m.MERGE+start)
    check(sha256(ctrl.encode()).hexdigest()==pins["C"], "C merge changed")
    body = source(ctrl, mode)
    candidate = ModuleType("tail41_"+mode)
    vars(candidate).update(route=route, scatter=m.screen.scatter)
    exec(compile(body, "<joint41."+mode+">", "exec"), vars(candidate))
    control = original["C"]
    check(candidate.reference is control.reference is xy.base.control
          and candidate.RESTORE==control.RESTORE=="select", "runtime binding")
    n,k = route["rows"], route["k"]
    order,inv = candidate.permutations(n,k)
    tail = order[k:]
    runs = 1+sum(a+1!=b for a,b in zip(tail,tail[1:]))
    check(runs==24 and len(tail)==n-k and [order[j] for j in inv]==list(range(n))
          and identity([order,inv])==layout["order_sha256"]==route["selector_sha"]
          and layout["pieces"]==[k,k,n-2*k], "tail coverage")
    return ({"C":control,"Z":candidate},
            dict(C=pins["C"],Z=sha256(body.encode()).hexdigest()), route)


def widths(cut, field):
    sizes = cut["pieces"]
    mode = cut["policy"]
    check(mode in ("goz","goz_o","goz_ou"), "bad arm policy")
    if (mode!="goz" and field=="o") or (mode=="goz_ou" and field in ("up","act")):
        return [sizes[0],sum(sizes[1:])]
    return sizes


def schedule(cut):
    k,second,last = cut["pieces"]
    check(k==second and last>0, "wrong partition")
    if cut["policy"]=="goz":
        return m.schedule(cut)
    ops = [["wo",k],["ar",k],["wo",second+last],["ar",second],["ar",last]]
    for i,rows in enumerate(cut["pieces"]):
        if i<len(widths(cut,"up")):
            ops.append(["wup",widths(cut,"up")[i]])
        ops.extend([["wd",rows],["ar",rows]])
    return ops+[["wq",rows] for rows in cut["pieces"]]


def tracer():
    # Keep the existing identity checks, independent eleven logical
    # references and bitwise tests, changing only expected launch heights.
    text = inspect.getsource(m.trace)
    text = m.edit(text, '[len(p) for p in parts]==cut["pieces"]',
                  '[len(p) for p in parts]==widths(cut,key)')
    ns = dict(vars(m), schedule=schedule, widths=widths)
    exec(compile(text, "<joint41.trace>", "exec"), ns)
    return ns["trace"]


def engine(mode):
    """Private copy of the selective chain. Do not edit the sealed parent."""
    check(mode in MODES, "bad variant")
    for mod,name,pin in ((base,"chain32.py",PARENT),(m,"mix27.py",MIX),
                         (select37,"select37.py",POLICY)):
        path = HERE/name
        check(not path.is_symlink() and Path(mod.__file__).resolve()==path and sha(path)==pin,
              "wrong parent "+name)
    check(select37.HERE==HERE and base.z.MODE=="Z", "export Q38_TILE28=Z")
    raw = select37.render("chain", (HERE/"chain32.py").read_bytes()).decode()
    raw = m.edit(raw, '        return {a:flows["C"] for a in ARMS},cfg["variants"],cuts',
                 '''        check(pins==cfg["program_sha256"],"chain source changed")
        return flows,cfg["variants"],cuts''')
    lib = ModuleType("joint41_chain")
    lib.__file__ = str(HERE/"chain32.py")
    lib.weights = select37.weights
    exec(compile(raw, lib.__file__, "exec"), vars(lib))
    original_spec, configure = lib.spec, lib.configure
    names = dict(C="goz",Z="goz_"+mode)

    def choices(control,which):
        check((control,which)==("goz",mode), "policy drift")
        return names.copy()

    def spec(src,policies,width):
        check(policies==names, "wrong layout pairing")
        s = original_spec(src,dict(C="c",Z="goz"),width)
        # One shared, round-trip-verified NZ allocation per selected weight.
        s["actual"]["C"] = dict(s["actual"]["Z"])
        s["changes"] = []
        return s

    def build(prev,geom,formats,policies,origin):
        cfg = configure(prev,geom,formats,policies,origin)
        pins = None
        for by_arm in cfg["layouts"].values():
            _,actual,route = programs(by_arm["C"],mode)
            check(actual["C"]==cfg["parent_core_sha256"]!=actual["Z"]
                  and (pins is None or actual==pins)
                  and all(by_arm[a]["logical"]==route["logical"] for a in names),
                  "program or layout drift")
            pins = actual
        extra = {f:sha(HOME/f) for f in ("joint41.py","joint41_owner.sh")}
        cfg["sources"].update(extra)
        cfg.update(stage="joint41", mode=mode, parent_plan=cfg.pop("pin"),
                   program_sha256=pins, tail_runs=24, forecast_only=False,
                   variants={a:identity([pins[a],names[a],cfg["sources"]]) for a in names},
                   scope="TP4 Q32 mixed projection chain only; no model timing",
                   control="join25.C + selective S38 weights in both arms",
                   same_weights=True, ar_pieces=6, inner_timing_events=False)
        cfg["pin"]=identity(cfg)
        return cfg

    join = Proxy(m.j, programs=lambda layout: programs(layout,mode))
    lib.m = Proxy(m,j=join,schedule=schedule,trace=tracer())
    lib.choices,lib.spec,lib.configure = choices,spec,build
    return lib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=MODES)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("results",type=Path,nargs="?")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--screen",type=Path)
    parser.add_argument("--pin")
    args = parser.parse_args()
    lib = engine(args.mode)
    params = ("goz",args.mode,args.screen)
    if args.out:
        check(args.pin and not args.results, "run needs frozen plan")
        lib.run(args.candidate,args.out,args.pin,*params)
        return
    check(bool(args.results)==bool(args.pin), "audit requires frozen plan")
    if args.results:
        doc = lib.audit(args.candidate,args.results,args.pin,*params)
        doc.update(no_service_credit=True, candidate=args.mode,
                   screening_passed=doc["passed_frames"]==4)
    else:
        doc = lib.plan(args.candidate,*params)[0]
    print(json.dumps(doc,sort_keys=True,allow_nan=False))
    if args.results and not doc["screening_passed"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()
