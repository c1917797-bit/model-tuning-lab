"""Build/check a standalone three-piece ALT deployment from a pinned parent.

python3 -B tri21_deploy.py {build,check} "$D/tw19altlive" "$D/<fresh-dir>"
python3 -B tri21_deploy.py {build,check} "$D/tw21gdn" "$D/<other-dir>" --gdn

k is the row count of EACH of the first two pieces. The last has n-2*k.
On yyp the four replay peak allocation deltas (three minus ALT, MiB)
were -9.82, -8.41, -9.56, -8.23 for n=7184,7200,7722,7218 respectively.
These were projection-only diagnostics, not service memory headroom.
Keep the six-buffer startup reserve (495452160 bytes at 8064 rows) and
the two-entry host queue unchanged for both parent choices.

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
PARENT = "f57065e79ddd85a8240efa0fc5c4750b289fb376bae894c60bae2afa0c489a09"
GDN_PARENT = "93f714d8025df211cbd37cd9648098ccc70dae3beb61e0351c1cd8e9b48817fd"
TRANSFORM = "11fc3729fd2e4e7ee607632e1d7d633fb6fea10634d88a39af5c73cd5264c310"
# The exact function source tested by tri21_replay, including the three-piece row map.
CANDIDATE = "390dc1d4b65905eab281e0fc56f2d5cfe7d8a586a386ec677566576137cb44b7"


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


def render(parent, gdn=False):
    parent = Path(parent)
    if parent.is_symlink() or not parent.is_dir():
        raise ValueError("invalid ALT parent")
    parent_pin = GDN_PARENT if gdn else PARENT
    spec = json.loads(read(parent/MANIFEST, parent_pin))
    if (spec["internal_residual_edges"], spec["measure_host_depth"],
            spec["verify_buffers"], spec["measure_buffers"]) != (62,2,6,6):
        raise ValueError("unexpected edge, queue or reserve")
    if (spec.get("gdn21_base") == PARENT) != gdn:
        raise ValueError("wrong GDN parent")
    files = {name: read(parent/name, pin) for name, pin in spec["files"].items()}
    # mp_run.py and the verified plugin file inventories are unchanged.
    # GDN is inherited as a separate pinned deployment, never switched
    # at runtime. Both variants require an independent verification owner.
    path = HERE/"tri21_flow.py"
    source = read(path, TRANSFORM, source=True)
    mod = ModuleType("tri21_flow")
    exec(compile(source, str(path), "exec"), mod.__dict__)
    files["tw_lean.py"] = mod.render(files["tw_lean.py"])
    if digest(files["tw_lean.py"]) != CANDIDATE:
        raise ValueError("projection differs from the replay")
    # Keep service and Q32/Q64 audit cuts in sync with the replay across
    # the complete admitted interval. No changes to the ALT Block itself.
    if any(mod.width(n) != ((n+576)//1152)*384 for n in range(7168,8065,2)):
        raise ValueError("width policy differs from replay")
    old, new = b"((n+23)//24)*12", b"((n+576)//1152)*384"
    for name in ("tw_live.py", "audit_live.py", "q64_audit.py"):
        if files[name].count(old) != 1:
            raise ValueError("unexpected cut anchor " + name)
        files[name] = files[name].replace(old,new)
        compile(files[name],name,"exec")
    spec.update(tri21_base=parent_pin,tri21_gdn=gdn,
                tri21_piece_rows=["k","k","n-2*k"],tri21_k=new.decode(),
                tri21_sources={path.name: TRANSFORM,
                    "tri21_deploy.py": digest(read(HERE/"tri21_deploy.py",source=True))},
                tri21_original_core=spec["files"]["tw_lean.py"],
                files={name:digest(data) for name,data in files.items()})
    files[MANIFEST] = (json.dumps(spec, indent=2, sort_keys=True)+"\n").encode()
    return files


def deploy(parent, out, create, gdn=False):
    parent, out = Path(parent), Path(out)
    files = render(parent,gdn)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "check"))
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gdn",action="store_true",help="require the pinned tw21gdn parent")
    args = parser.parse_args()
    print(json.dumps(deploy(args.parent, args.output, args.action == "build",args.gdn), sort_keys=True))
