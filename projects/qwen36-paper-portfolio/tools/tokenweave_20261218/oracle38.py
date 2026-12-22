"""Build the Q64 S verification child of the sealed tw26c64 deployment.

No NPU launch, profiling or changes to the installed stack. Verification
returns candidate outputs. Only the private reference sees restored ND.
An operator still needs independent verification receipts before timing.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import select37

HERE = Path(__file__).resolve().parent
MANIFEST = "LEAN_VARIANT.json"
PARENT = "ec9fd3e353f3df67153688dd924b458535c989542014aec34e1cfb3ec4f4e67e"
LIVE = "5dfcdb20b1c5b12059065e00164cdc54da4adbbf50dca51bdfba38afdcade366"
POLICY = "789d5800618ab756c385071e702cd3b35c29a7d213c7bff04325f76c8f8bde19"
FILES = set(("audit_live.py audit_mix.py measure.json mp_run.py q64_audit.py "
             "q64_live.py tw_capture.py tw_lean.py tw_live.py tw_stream.py "
             "verify.json vtc22.py vtc22_audit.py").split())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(b):
    return sha256(b).hexdigest()


def read(path, pin=None):
    require(path.is_file() and not path.is_symlink(), "invalid file " + path.name)
    data = path.read_bytes()
    require(pin is None or digest(data) == pin, "hash mismatch " + path.name)
    return data


# Only called in the original verify branches. We have already compared
# each load-time ND -> NZ -> ND round trip to the pre-conversion parameter.
# The restored ND scratch has the same lifetime as this one GEMM.
ORACLE = r'''
def _nd38(block, weight, role):
    import torch_npu as npu
    i = block.layer
    check(block.verify and 0 <= i < 63, "reference scope")
    qz = (i + 1) % 4 != 3
    shape = {"o": (5120, 1536), "up": (8704, 5120),
             "q": (4096 if qz else 3584, 5120)}[role]
    selected = role != "q" or qz
    fmt = 29 if selected else 2
    check(tuple(weight.shape) == shape and weight.dtype == block.t.bfloat16
          and int(npu.get_npu_format(weight)) == fmt, "resident role")
    if not selected:
        return weight
    restored = npu.npu_format_cast(weight.detach(), 2)
    check(int(npu.get_npu_format(restored)) == 2 and
          restored.untyped_storage().data_ptr() != weight.untyped_storage().data_ptr()
          and restored.shape == weight.shape and restored.dtype == weight.dtype
          and restored.device == weight.device and restored.is_contiguous()
          and restored.storage_offset() == 0, "ND reference storage")
    block.nd38.append((i, role))
    return restored
'''


LOAD = r'''
_register38 = register
def register():
    _register38()
    if not os.getenv("Q38_WEAVE_DIR"):
        return
    from types import ModuleType
    from hashlib import sha256
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    old = NPUModelRunner.load_model
    if getattr(old, "_resident38", False):
        return
    check(sha256(_PACK38).hexdigest() == _SHA38, "resident loader")
    packer = ModuleType("pack38")
    exec(compile(_PACK38, "<pack38>", "exec"), vars(packer))
    def record(data):
        rank = data["rank"]
        check(physical(rank) == rank + 2, "resident rank")
        out = Path(os.environ["Q38_WEAVE_DIR"]).parent / "q38_resident38"
        out.mkdir(mode=0o700, exist_ok=True)
        check(not out.is_symlink() and not out.stat().st_mode & 0o077, "resident directory")
        data.update(physical=rank+2, source=sha(__file__), pid=os.getpid(),
                    packer=_SHA38, mode=os.environ["Q38_WEAVE_MODE"])
        with (out / f"rank-{rank}.json").open("x", encoding="utf-8") as f:
            print(json.dumps(data, sort_keys=True), file=f)
    wrapped = packer.wrap_load_model(old, record)
    wrapped._resident38 = True
    NPUModelRunner.load_model = wrapped
'''


def plugin(parent, pack):
    require(digest(parent) == LIVE, "live parent")
    src = parent.decode()
    change = select37.edit
    src = change(src, "        self.flags=[]",
                 "        self.nd38=[] if verify else None\n        self.flags=[]")
    # Phase has advanced BEFORE advance(). Only O and GateUp GEMMs
    # produce phase reduce1 and activation respectively. Verify the two
    # callers statically to avoid touching reductions, norm and SwiGLU.
    for phase in ("reduce1", "activation"):
        require(src.count(f'            self.phase="{phase}"\n'
                          '            return self.advance(op,args,kw)') == 1, "gemm phase")
    src = change(src, "            self.native=op(x,*args[1:],**kw)",
                 '''            if self.phase in ("reduce1","activation"):
                role="o" if self.phase=="reduce1" else "up"
                self.native=op(x,_nd38(self,args[1],role),*args[2:],**kw)
            else:
                self.native=op(x,*args[1:],**kw)''')
    src = change(src, "self.compare(self.q,op(self.native,*args[1:],**kw))",
                 'self.compare(self.q,op(self.native,_nd38(self,w,"q"),*args[2:],**kw))')
    src = change(src, '            return ans\n        finally:\n            cls.fx_run_eagerly=old',
                 '''            if self.verify:
                expected=[(i,r) for i in range(63) for r in ("o","up","q")
                          if r!="q" or (i+1)%4!=3]
                check(len(expected)==173 and self.nd38==expected,"independent ND coverage")
            return ans
        finally:
            cls.fx_run_eagerly=old''')
    src += ORACLE + f"\n_SHA38={digest(pack)!r}\n_PACK38={pack!r}\n" + LOAD
    compile(src, "<tw_live.S38>", "exec")
    return src.encode()


def render(parent):
    require(parent.is_dir() and not parent.is_symlink(), "invalid parent")
    doc = json.loads(read(parent/MANIFEST, PARENT))
    require(set(doc["files"]) == FILES and doc["ba_order"] == "logical"
            and doc["route26"] == "contiguous", "parent contract")
    files = {k: read(parent/k, v) for k,v in doc["files"].items()}
    require(Path(select37.__file__).resolve() == HERE/"select37.py" and
            digest(read(HERE/"select37.py").replace(b"\r\n", b"\n")) == POLICY,
            "policy drift")
    pack = select37.render("pack", read(HERE/"pack33.py"))
    files["tw_live.py"] = plugin(files["tw_live.py"], pack)
    pins = {k: digest(v) for k,v in files.items()}
    require({k for k in pins if pins[k] != doc["files"][k]} == {"tw_live.py"}, "file set")
    doc.update(files=pins, scope="S38 pending independent numerical review",
               parent38=PARENT, loader38=digest(pack), policy38=POLICY,
               reference38="173 resident weights re-expanded to ND per verified mixed step",
               generator38=digest(read(Path(__file__)).replace(b"\r\n", b"\n")))
    files[MANIFEST] = (json.dumps(doc, sort_keys=True, indent=2)+"\n").encode()
    return files


def deploy(parent, out, build):
    files = render(parent)
    require(not out.is_symlink() and parent.resolve() != out.resolve()
            and parent.resolve() not in out.resolve().parents, "unsafe target")
    if build:
        out.mkdir(mode=0o700)
        for k, body in files.items():
            with (out/k).open("xb") as f:
                f.write(body)
    for k, body in files.items():
        read(out/k, digest(body))
    return dict(parent=PARENT, manifest=digest(files[MANIFEST]), live=digest(files["tw_live.py"]),
                packer=json.loads(files[MANIFEST])["loader38"], verified=False, formal=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("build","check"))
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    print(json.dumps(deploy(a.parent, a.out, a.op == "build"), sort_keys=True))
