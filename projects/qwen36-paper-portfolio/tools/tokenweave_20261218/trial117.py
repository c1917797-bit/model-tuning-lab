"""S117. Can paired gate bands pay the peak cost of an asymmetric TP4 pipeline?

Only screen Q32 captured projection chains. No service, BA, attention or
state credit. Reuse S81's verified S38 control, not its four-piece variant.
"""
import argparse
from hashlib import sha256
import inspect
import json
from pathlib import Path

import trial81 as base
from trial81 import m, j, check, HOME
import front28 as front
import stripe104 as stripes

MODE = "trial117"
NAMES = {"C": "goz", "Z": "goz_"+MODE}
FIRST, SECOND = 1152, 3072
PINS = {
    "trial81.py": "00eb3e3e1ff5cb4411191338dbb83bf514b737a1284b7b30e761942101b8bc1d",
    "front28.py": "ce8a3c8d08c7a09002a1e757872d3ede8b182cd264611c2708d5691665047505",
    "stripe104.py": "a82a36c65844904c27faaeb51d6ba28037346db9362b0d26aad729af8da82c27",
}
FULL = '''            up = linear(h["value"], d["wup"])
            activation = t.ops.npu.npu_swiglu(up)
            del up
            a = linear(activation, d["wd"])
            del activation'''
BANDS = '''            a = striped_ffn(t, t.ops.npu.npu_swiglu, h["value"], d["bands"], d["wd"])'''


def programs(layout):
    original,pins,route=m.j.programs(layout)
    n=layout["rows_examined"]
    raw=Path(original["A"].__file__).read_bytes()
    check(sha256(raw).hexdigest()==j.xy.LEAN,"parent source")
    anchor='            if packed_out and key == "res2":'
    body=m.edit(raw.decode(),anchor,m.MERGE+anchor)
    check(sha256(body.encode()).hexdigest()==pins["C"]==base.flow81.PARENT,"control pin")
    check(layout["pieces"]==[layout["k"],layout["k"],n-2*layout["k"]],"original cut")
    mid=(FIRST+SECOND)//2
    delta=FIRST-mid
    # Holdouts get their own height, still subject to the K64 row proof.
    check(7168<=n<=8064 and n%2==0 and front.CUTS["K"]==(FIRST,SECOND),"unsupported frame")
    describe=m.instantiate(front.describe,FRAMES=[(None,None,n)])
    certify=m.instantiate(m.certify,describe=describe)
    target,inverse=describe(n,mid,delta)
    z,pin=front.compile_variant(m.edit(body,FULL,BANDS),FIRST,SECOND,target)
    z.striped_ffn=stripes.ffn
    ctrl=original["C"]
    rows,rev=ctrl.permutations(n,layout["k"])
    check(j.identity([rows,rev])==route["selector_sha"]==layout["order_sha256"],"control")
    cut=certify(z,dict(layout,k=mid),ctrl.permutations(n,mid)[0],delta)
    check(cut["logical"]==target["logical"] and z.permutations(n,mid)[1]==inverse
          and cut["order_sha256"]!=layout["order_sha256"],"inverse")
    return dict(C=ctrl,Z=z),dict(C=pins["C"],Z=pin),route,dict(cut,policy=NAMES["Z"])


def schedule(cut):
    if cut["policy"]=="goz":
        return m.schedule(cut)
    check(cut["policy"]==NAMES["Z"],"arm")
    return [[op,n] for group in (("wo","ar"),("gate0","gate1","wd","ar"),("wq",))
            for n in cut["pieces"] for op in group]


def pack(t,npu,d,entries,expected,shapes):
    meta=j.base.pack(t,npu,d,entries,expected,shapes)
    # This additional copy is resident on both sides of each measured pair.
    # Record the separate logical byte count; it is not dynamic peak savings.
    bands=[]
    for src in stripes.split_weights(t,d["wup"]):
        nz=npu.npu_format_cast(src,29)
        check(list(nz.shape)==[4352,5120] and int(npu.get_npu_format(nz))==29
              and nz.dtype==t.bfloat16 and nz.device==d["x"].device
              and t.equal(npu.npu_format_cast(nz,2).view(t.int16),src.view(t.int16)),"stripe pack")
        bands.append(nz)
    check(len(bands)==2 and len({w.data_ptr() for w in [*bands,entries["C"][0]["wup"]]})==3,
          "stripe alias")
    entries["Z"][0]["bands"]=tuple(bands)
    return meta


def tracer():
    # Keep the original ALL_FIELDS proof. Assemble the two raw gate/up
    # pairs in the capture's column order only in the untimed preflight.
    source=inspect.getsource(m.trace)
    a=source.index("    def linear(")
    b=source.index("    def checked_ar(")
    source=m.edit(source,source[a:b],'''    bands=state.get("bands",())
    check(len(bands)==(0 if cut["policy"]=="goz" else 2),"trace bands")
    pres=[]
    acts=[]
    def linear(x,w):
        for i,weight in enumerate(bands):
            if w is weight:
                check(i==len(pres)==len(acts),"gate order")
                calls.append(["gate"+str(i),len(x)])
                y=t.nn.functional.linear(x,w)
                pres.append(y.chunk(2,dim=1))
                return y
        key=next(v for v in ("wo","wup","wd","wq") if w is d[v])
        calls.append([key,len(x)])
        y=t.nn.functional.linear(x,w)
        if key!="wq":
            fields[{"wo":"o","wup":"up","wd":"down"}[key]].append(y)
        return y
    def act(x):
        y=t.ops.npu.npu_swiglu(x)
        if bands:
            acts.append(y)
            if len(acts)==2:
                fields["up"].append(t.cat([v for pair in zip(*pres) for v in pair],dim=1))
                fields["act"].append(t.cat(acts,dim=1))
                acts.clear()
                pres.clear()
        else:
            fields["act"].append(y)
        return y
''')
    ns=dict(vars(m),schedule=schedule)
    exec(compile(source,"<trial117.trace>","exec"),ns)
    return ns["trace"]


def engine():
    for name,pin in PINS.items():
        check(j.sha(HOME/name)==pin,"source "+name)
    check(all(Path(mod.__file__).resolve().parent==HOME for mod in (base,front,stripes)),"import")
    lib=m.instantiate(base.engine,MODE=MODE,NAMES=NAMES,programs=programs)()
    build=lib.configure
    def configure(*args):
        cfg=build(*args)
        cfg.pop("pin")
        cfg["sources"].update({f:j.sha(HOME/f) for f in (*PINS,"trial117.py","trial117_owner.sh")})
        cfg.update(ar_pieces={"C":6,"Z":6},same_weights=False,same_logical_weights=True,
                   extra_resident_band_bytes=2*8704*5120,bands=2,first_two=[FIRST,SECOND],
                   variants={a:j.identity([cfg["program_sha256"][a],NAMES[a],cfg["sources"]])
                             for a in NAMES})
        cfg["pin"]=j.identity(cfg)
        return cfg
    lib.configure=configure
    lib.m=j.Proxy(lib.m,trace=tracer(),schedule=schedule)
    lib.kernels=m.instantiate(lib.kernels,m=lib.m,pack=pack)
    return lib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("results", type=Path, nargs="?")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--screen", type=Path)
    parser.add_argument("--pin")
    args = parser.parse_args()
    lib = engine()
    params = ("goz", MODE, args.screen)
    if args.out:
        check(args.pin and not args.results, "run needs frozen plan")
        lib.run(args.candidate, args.out, args.pin, *params)
        return
    check(bool(args.results) == bool(args.pin), "audit requires frozen plan")
    if not args.results:
        doc = lib.plan(args.candidate, *params)[0]
    else:
        doc = lib.audit(args.candidate, args.results, args.pin, *params)
        check(doc["exact_chain_checks"] == 2272 and doc["config"]["stage"] == "trial117"
              and doc["comparison"] == "goz_trial117_vs_goz", "incomplete S117 comparison")
        doc.update(no_service_credit=True, candidate=MODE, screening_passed=doc["passed_frames"] == 4)
    print(json.dumps(doc, sort_keys=True, allow_nan=False))
    if args.results and not doc["screening_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
