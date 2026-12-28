"""Build the opt-in burst candidate from the frozen 0.2.0 wheel, offline.

Run with an unused output path. The delivery wheel and checkout are inputs only.
"""
import ast
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
from unittest.mock import patch
import zipfile

import build297 as base


HERE = Path(__file__).resolve().parent
VERSION = "0.2.3rc1"
STEM = "q38_weave-" + VERSION
DIST = STEM + ".dist-info"
WHEEL = STEM + "-py3-none-any.whl"
PAYLOAD = base.NAMES | {DIST+"/"+f for f in ("entry_points.txt", "METADATA")}
PARENT = base.PROJECT/"wheels/q38_weave-0.2.0-py3-none-any.whl"
PARENT_SHA = "044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f"
TEMPLATE_SHA = "e345fc6a927754aff1e0f2b30cb324570be6c2e8d5e204bda4156917466372e1"


def configure():
    return patch.multiple(base, VERSION=VERSION, STEM=STEM, DIST=DIST, WHEEL=WHEEL, PAYLOAD=PAYLOAD)


def sources(extra, origin=PARENT):
    blob = origin.read_bytes()
    base.need(base.digest(blob) == PARENT_SHA, "unexpected delivery wheel")
    with zipfile.ZipFile(BytesIO(blob)) as z:
        raw = {f"q38_weave/{n}.py": z.read(f"q38_weave/{n}.py") for n in base.MODULES}
    init = "q38_weave/__init__.py"
    worker = b"    from vllm_ascend.worker.worker import NPUWorker"
    base.need(raw[init].count(worker) == raw[init].count(b"q38_weave 0.2.0 ") == 1, "entry drift")
    raw[init] = raw[init].replace(worker, b"    from . import intake\n    intake.register()\n"+worker).replace(
        b"q38_weave 0.2.0 ", ("q38_weave "+VERSION+" ").encode())
    data = extra.read_bytes().replace(b"\r\n", b"\n")
    tree = ast.parse(data, filename=str(extra))
    base.need(sum(isinstance(node, ast.FunctionDef) and node.name == "register"
                  for node in tree.body) == 1, "missing or duplicated register")
    raw["q38_weave/intake.py"] = data
    base.need(set(raw) == base.NAMES, "candidate payload")
    return raw


def project():
    template = (base.PROJECT/"pyproject.toml").read_bytes().replace(b"\r\n", b"\n")
    base.need(base.digest(template) == TEMPLATE_SHA, "project metadata drift")
    return template.replace(b'version = "0.2.1"', b'version = "'+VERSION.encode()+b'"')


def build(dest, extra=HERE/"burst365.py"):
    dest = dest.absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    raw = sources(extra)
    metadata = project()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        src = work/"source"
        (src/"src/q38_weave").mkdir(parents=True)
        for name, data in raw.items():
            (src/"src"/name).write_bytes(data)
        (src/"pyproject.toml").write_bytes(metadata)
        pip = [sys.executable, "-B", "-m", "pip", "--disable-pip-version-check", "--no-cache-dir", "-q"]
        sp.run(pip+["wheel", "--no-index", "--no-deps", "--no-build-isolation", "--wheel-dir", str(work), "."],
               cwd=src, env=dict(os.environ, SOURCE_DATE_EPOCH="1798416000", PYTHONHASHSEED="0"), check=True)
        wheel = work/WHEEL
        pin = base.digest(wheel.read_bytes())
        with configure():
            hashes = base.verify(wheel, raw, pin)
            site = work/"site"
            sp.run(pip+["install", "--no-index", "--no-deps", "--no-compile", "--target",
                        str(site), str(wheel)], cwd=work, check=True)
            base.site_check(site, hashes)
        files = {"src/"+n: data for n, data in raw.items()}
        files.update({"pyproject.toml": metadata, "wheels/"+WHEEL: wheel.read_bytes()})
    dest.mkdir(mode=0o700)
    (dest/"src/q38_weave").mkdir(parents=True)
    (dest/"wheels").mkdir()
    manifest = []
    for name, data in sorted(files.items()):
        with (dest/name).open("xb") as out:
            out.write(data)
        manifest.append(f"{base.digest(data)}  {name}\n")
    with (dest/"SHA256SUMS").open("xb") as out:
        out.write("".join(manifest).encode())
    return dict(wheel=str(dest/"wheels"/WHEEL), sha256=pin, parent=PARENT_SHA,
                intake=hashes["q38_weave/intake.py"], version=VERSION)


if __name__ == "__main__":
    print(json.dumps(build(Path(sys.argv[1])), sort_keys=True))
