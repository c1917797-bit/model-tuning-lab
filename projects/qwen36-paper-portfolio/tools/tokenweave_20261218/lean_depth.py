"""Build/check a select-only depth-two measurement variant. See LEAN_DEPTH.md."""
import argparse
import hashlib
import json
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
PARENT_SHA = "7652521e4b7767c57e2520167ab9f25fe99a0386897b6ac9a9b2218ea6c3cb2b"
MANIFEST = "LEAN_VARIANT.json"
BEFORE = '''        if not self.verify and getattr(self,"previous_output",None) is not None:
            # The next Attention/GDN is already queued. Wait on the earlier
            # output only, leaving the current attention free to overlap host
            # dispatch. A per-rank event bounds cross-stream allocator lag.
            self.previous_output.synchronize()
'''
AFTER = '''        if not self.verify and self.stream is not None:
            self.previous_output=t.npu.Event()
            self.previous_output.record()
'''
SUBMIT = '''        out=flow.compute(t,self.d,ar,norm,self.order,self.k,self.stream)
'''
WAIT_TWO = '''        if not self.verify and self.stream is not None:
            # Block belongs to a single forward. Retire only i-2 on the host.
            # The last two outputs retain their existing device dependencies.
            if self.layer==0:
                self.pending_outputs=[]
            elif len(self.pending_outputs)==2:
                self.pending_outputs[0].synchronize()
                self.pending_outputs.pop(0)
'''
RECORD_TWO = '''        if not self.verify and self.stream is not None:
            ready=t.npu.Event()
            ready.record()
            self.pending_outputs.append(ready)
'''


def sha(data):
    return hashlib.sha256(data).hexdigest()


def parent():
    # Execute only the exact, checked sibling source. No sys.path or pyc lookup.
    path = HERE/"lean_variant.py"
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing lean_variant.py")
    code = path.read_bytes().replace(b"\r\n",b"\n")
    if sha(code)!=PARENT_SHA:
        raise ValueError("lean_variant.py generator drift")
    mod = ModuleType("lean_variant")
    mod.__file__ = str(path)
    exec(compile(code, str(path), "exec"), mod.__dict__)
    return mod


def render(source, lean, buffers, verify_buffers=16):
    gen = parent()
    files = gen.render(source, lean, "select", buffers, verify_buffers)
    manifest = json.loads(files[MANIFEST])
    gen.need(manifest["generator_sha256"]==PARENT_SHA and manifest["restore"]=="select",
             "wrong parent")
    live = files["tw_live.py"].decode("utf-8")
    old, new = BEFORE+SUBMIT+AFTER, WAIT_TWO+SUBMIT+RECORD_TWO
    changed = gen.replace(live, old, new)
    gen.need(gen.replace(changed, new, old)==live and changed.count(SUBMIT)==1,
             "non-local change")
    compile(changed, "tw_live.py", "exec")
    files["tw_live.py"] = changed.encode("utf-8")
    manifest.update(
        parent_generator_sha256=PARENT_SHA,
        generator_sha256=sha(Path(__file__).read_bytes().replace(b"\r\n",b"\n")),
        parent_manifest_sha256=sha(files[MANIFEST]),
        parent_tw_live_sha256=manifest["files"]["tw_live.py"],
        measure_host_depth=2,
    )
    manifest["files"]["tw_live.py"] = sha(files["tw_live.py"])
    gen.need({k:sha(v) for k,v in files.items() if k!=MANIFEST}==manifest["files"],
             "unexpected additional changes")
    files[MANIFEST]=(json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode("utf-8")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("build","check"))
    parser.add_argument("--source",type=Path,default=HERE)
    parser.add_argument("--lean",type=Path,default=HERE/"tw_lean.py")
    parser.add_argument("--output","--out",type=Path,required=True)
    parser.add_argument("--restore",choices=("select",),default="select")
    parser.add_argument("--buffers",type=int,required=True,help="measure startup reserve count")
    parser.add_argument("--verify-buffers",type=int,default=16,help="verify startup reserve count")
    a=parser.parse_args()
    files=render(a.source,a.lean,a.buffers,a.verify_buffers)
    manifest=parent().materialize(a.output,files,a.action=="build")
    print(json.dumps(dict(output=str(a.output.resolve()),manifest_sha256=sha(files[MANIFEST]),
                          **manifest),sort_keys=True))


if __name__=="__main__":
    main()
