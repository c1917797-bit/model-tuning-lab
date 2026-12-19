"""Build/check a standalone ALT tail restoration deployment from pinned tw19altlive.

python3 -B tail21_deploy.py {build,check} "$D/tw19altlive" "$D/<fresh-dir>"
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
TRANSFORM = "9951662ffcedcddd5d88b85df0f722a0cc70b485ff20a0382d03bae92a579141"
# The exact function source tested by tail21_replay, including both waits.
CANDIDATE = "3ed332ce8c22eb8c3e1c6aeb17623369fa437543c7d4d8f579a1d2f2e80c4a2f"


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


def render(parent):
    parent = Path(parent)
    if parent.is_symlink() or not parent.is_dir():
        raise ValueError("invalid ALT parent")
    spec = json.loads(read(parent/MANIFEST, PARENT))
    files = {name: read(parent/name, pin) for name, pin in spec["files"].items()}
    # Both specs already load the four-file plugin. The ALT Block enforces
    # 62 residual links, 63 calls and 189 verification flags per hit. Its
    # auditor binds each worker's actual tw_lean digest to the staged file.
    # Preserve the deployed Block, auditors, runner and two specs verbatim.
    path = HERE/"tail21_flow.py"
    source = read(path, TRANSFORM, source=True)
    mod = ModuleType("tail21_flow")
    exec(compile(source, str(path), "exec"), mod.__dict__)
    files["tw_lean.py"] = mod.render(files["tw_lean.py"])
    if digest(files["tw_lean.py"]) != CANDIDATE:
        raise ValueError("projection differs from the replay")
    spec["tail_base"] = PARENT
    spec["tail_sources"] = {path.name: TRANSFORM,
                            "tail21_deploy.py": digest(read(HERE/"tail21_deploy.py", source=True))}
    spec["tail_original_core"] = spec["files"]["tw_lean.py"]
    spec["files"]["tw_lean.py"] = CANDIDATE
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "check"))
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(deploy(args.parent, args.output, args.action == "build"), sort_keys=True))
