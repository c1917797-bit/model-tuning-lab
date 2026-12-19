"""Build/check a four-file direct residual deployment from the frozen tri21 service.

python3 -B alt22_deploy.py {build,check} "$D/tw21tl" "$D/<fresh-dir>"
python3 -B alt22_deploy.py proof "$D/tw21tl" "$D/<fresh-dir>" --owner "$owner"
The additional proof checks the three actual residual inputs per layer.
It supplements the standard HTTP, native boundary and owner audits.
Q64 verify uses external q64_budget21.py with this manifest digest.
Q64 measure uses the original q64_live.py with the matching verified owner.
Use the generated mp_run.py with verify.json first, then measure.json in
a separate owner. Run audit_mix.py and audit_live.py from this deployment.
No weights, captures, installed packages, owners or services are touched.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
MANIFEST = "LEAN_VARIANT.json"
PARENT = "5a09b4ec6b2abe04f1addeb5686308a9ad4c10c3f3391a5baafa4fb2a044901d"
TRANSFORM = "a999e899cc453fd41cd2f102097c5f6977b4f1ae624c1d3cf5a7c13341a14af3"
# The exact function source tested by alt22_replay, including the owner-stream guard.
CANDIDATE = "bb5a966e8f73514189bb654124d3f8f33653ac382bca25b27009bd9e0a8b258d"


def digest(data):
    return sha256(data).hexdigest()


def read(path, pin=None, *, source=False):
    if path.is_symlink() or not path.is_file():
        raise ValueError("invalid file " + str(path))
    data = path.read_bytes()
    if source:
        data = data.replace(b"\r\n", b"\n")
    if pin is not None and digest(data) != pin:
        raise ValueError("drift " + str(path))
    return data


# In verification only, intercept the very same norm callback as the
# deployed flow. Compare each actual AddNorm1 input on its consumer stream
# against an independent gather of the full native residual. The native
# input remains live until compute has joined both streams. No extra reads
# of intermediate residuals occur during measure.
VERIFY = '''        if self.verify:
            observed = []
            def verifying_norm(y,res,w):
                if w is self.d["w1"]:
                    i = len(observed)
                    check(i<3, "extra residual consumer")
                    if self.layer:
                        check(res is self.d["res"].chunks[i],"ALT input identity")
                    rows = self.order[0].narrow(0,i*self.k,self.k if i<2 else self.n-2*self.k)
                    ref = t.index_select(self.input_ref,0,rows)
                    check(ref.shape==res.shape and ref.dtype==res.dtype==t.bfloat16,"input ABI")
                    observed.append(((res.view(t.int16)==ref.view(t.int16)) & t.isfinite(res)).all())
                return norm(y,res,w)
            out=flow.compute(t,self.d,ar,verifying_norm,self.order,self.k,self.stream)
            self.input_ref = None
            check(len(observed)==3,"missing residual consumer")
            # All three comm producers are joined by the flow. Copy only
            # three boolean scalars to a main-owned tensor, then give back
            # a consumption fence before the allocator can recycle them.
            try:
                self.inputs.append(t.stack(observed))
            finally:
                used = t.npu.Event()
                used.record()
                with t.npu.stream(self.stream):
                    self.stream.wait_event(used)
        else:
            out=flow.compute(t,self.d,ar,norm,self.order,self.k,self.stream)
'''


def add_input_proof(source):
    text = source.decode("utf-8")
    for old,new in (
            ('        self.flags=[]','        self.flags=[]\n        self.inputs=[]'),
            ('                check(native_res is not None,"ALT missing native residual")',
             '                check(native_res is not None,"ALT missing native residual")\n'
             '                self.input_ref=native_res'),
            ('        out=flow.compute(t,self.d,ar,norm,self.order,self.k,self.stream)\n',VERIFY),
            ('            status=torch.stack(block.flags).tolist()',
             '            status=torch.stack(block.flags).tolist()\n'
             '            inputs=torch.cat(block.inputs).tolist()\n'
             '            check(len(inputs)==189,"input coverage")\n'
             '            input_failed=[i for i,v in enumerate(inputs) if not v]'),
            ('failed=failed)),file=fp)',
             'failed=failed,input_checks=len(inputs),input_failed=input_failed)),file=fp)'),
            ('int(bool(failed))','int(bool(failed or input_failed))')):
        if text.count(old)!=1:
            raise ValueError("input verifier drift "+old)
        text = text.replace(old,new)
    compile(text,"<alt22.tw_live>","exec")
    return text.encode("utf-8")


def render(parent):
    parent = Path(parent)
    if parent.is_symlink() or not parent.is_dir():
        raise ValueError("invalid ALT parent")
    spec = json.loads(read(parent/MANIFEST, PARENT))
    files = {name: read(parent/name, pin) for name, pin in spec["files"].items()}
    if (spec["internal_residual_edges"],spec["measure_host_depth"],
            spec["verify_buffers"],spec["measure_buffers"],spec["tri21_gdn"]) != (62,2,6,6,False):
        raise ValueError("unexpected parent geometry or GDN")
    path = HERE/"alt22_flow.py"
    source = read(path, TRANSFORM, source=True)
    mod = ModuleType("alt22_flow")
    exec(compile(source, str(path), "exec"), mod.__dict__)
    files["tw_lean.py"] = mod.render(files["tw_lean.py"])
    if digest(files["tw_lean.py"]) != CANDIDATE:
        raise ValueError("projection differs from the replay")
    # Keep both launchers, audit ABIs and mode specs byte-identical.
    files["tw_live.py"] = add_input_proof(mod.render_live(files["tw_live.py"]))
    spec.update(alt22_base=PARENT,alt22_sources={path.name: TRANSFORM,
                "alt22_deploy.py": digest(read(HERE/"alt22_deploy.py",source=True))},
                alt22_original={name:spec["files"][name] for name in ("tw_lean.py","tw_live.py")},
                alt22_actual_input_checks_per_verified_step=189,
                files={name:digest(data) for name,data in files.items()})
    files[MANIFEST] = (json.dumps(spec, indent=2, sort_keys=True)+"\n").encode()
    return files


def deploy(parent, out, create):
    parent, out = Path(parent), Path(out)
    files = render(parent)
    if parent.resolve() in out.resolve().parents:
        raise ValueError("output must be independent of ALT")
    if create:
        out.mkdir(mode=0o700, parents=False, exist_ok=False)
        # Write the manifest last. Never reuse an interrupted deployment.
        for name, data in files.items():
            with (out/name).open("xb") as fp:
                fp.write(data)
    if out.is_symlink() or not out.is_dir():
        raise ValueError("invalid output")
    for path in out.iterdir():
        if path.is_symlink() or not path.is_file() or (
                path.name not in files and path.suffix.lower() in
                {".py", ".sh", ".pyc", ".pyd", ".so", ".pth", ".zip"}):
            raise ValueError("unexpected import " + path.name)
    for name, data in files.items():
        if read(out/name) != data:
            raise ValueError("output drift " + name)
    return dict(manifest_sha256=digest(files[MANIFEST]), **json.loads(files[MANIFEST]))


def proof(owner,output,doc):
    """Check supplemental verification receipts after normal service audits."""
    root = owner/"candidate"
    plan = json.loads(read(root/"ENTRY_PLAN.json"))
    spec = json.loads(read(output/"verify.json"))
    files = spec["plugins"][0]["files"]
    pins = {k:doc["files"][k] for k in files}
    if (json.loads(read(owner/"exit_code"))!=0 or plan["spec"]!=spec or
            plan["plugin_hashes"]!=pins or plan["simultaneous"] is not True):
        raise ValueError("not a successful verification owner")
    for name,pin in pins.items():
        read(root/"site"/name,pin)
    hashes,seen,pids = [],None,set()
    for rank in range(4):
        raw = read(root/"q38_weave"/f"rank-{rank}.jsonl")
        hashes.append(digest(raw))
        header,*rows = [json.loads(line) for line in raw.splitlines()]
        if (header["verify"] is not True or header["rank"]!=rank or header["physical"]!=rank+2 or
                header["source"]!=pins["tw_live.py"] or header["core"]!=pins["tw_lean.py"] or
                header["capture"]!=pins["tw_capture.py"] or header["reference"]!=pins["tw_stream.py"] or
                header["restore"]!="select" or header["buffers"]!=6 or not rows):
            raise ValueError("worker identity")
        pids.add(header["pid"])
        if seen is not None and seen!=rows:
            raise ValueError("inconsistent rank rows")
        seen = rows
        for i,row in enumerate(rows,1):
            n = row["n"]
            if not (7168<=n<=8064 and n%2==0 and row["k"]==((n+576)//1152)*384 and
                    row["step"]==i and row["calls"]==63 and row["checks"]==189 and
                    row["failed"]==[] and row.get("input_checks")==189 and row.get("input_failed")==[]):
                raise ValueError("missing or failed input/boundary checks")
    if len(pids)!=4:
        raise ValueError("duplicate PID")
    total = len(seen)*4*189
    return dict(owner=owner.name,manifest_sha256=doc["manifest_sha256"],trace_sha256=hashes,
                verified_steps=len(seen),actual_input_checks=total,boundary_checks=total,
                supplemental_only=True,formal=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "check", "proof"))
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--owner",type=Path)
    args = parser.parse_args()
    if (args.action=="proof") != bool(args.owner):
        parser.error("--owner is required only for proof")
    report = deploy(args.parent, args.output, args.action == "build")
    if args.owner:
        report = proof(args.owner,args.output,report)
    print(json.dumps(report,sort_keys=True))
