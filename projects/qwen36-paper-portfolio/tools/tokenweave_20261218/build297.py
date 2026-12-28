"""Build the isolated S297 candidate without modifying the deployed plugin."""
import base64
import csv
from hashlib import sha256
import importlib.metadata
import io
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import zipfile


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent/"plugin/q38_weave"
BASE = "fa3580638bbbad3f7f1d4d071dede8bba107485fcb0fabcd60d7852bed1eda93"
VERSION = "0.2.2rc1"
STEM = "q38_weave-"+VERSION
WHEEL = STEM+"-py3-none-any.whl"
DIST = STEM+".dist-info"
MODULES = {"__init__", "pack38", "tw_capture", "tw_lean", "tw_live", "tw_stream", "vtc22"}
NAMES = {"q38_weave/"+x+".py" for x in MODULES | {"intake"}}
PAYLOAD = NAMES | {DIST+"/"+f for f in ("entry_points.txt","METADATA")}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def entry(original):
    worker = b"    from vllm_ascend.worker.worker import NPUWorker"
    need(original.count(worker) == original.count(b"q38_weave 0.2.1 ") == 1, "entry drift")
    return original.replace(worker, b"    from . import intake\n    intake.register()\n"+worker).replace(
        b"q38_weave 0.2.1 ", ("q38_weave "+VERSION+" ").encode())


def sources(project, extra):
    old = project/"wheels/q38_weave-0.2.1-py3-none-any.whl"
    need(digest(old.read_bytes()) == BASE, "base release")
    raw = {}
    with zipfile.ZipFile(old) as z:
        for name in sorted(MODULES):
            path = "q38_weave/"+name+".py"
            raw[path] = z.read(path)
            need((project/"src"/path).read_bytes() == raw[path], "base source")
    raw["q38_weave/__init__.py"] = entry(raw["q38_weave/__init__.py"])
    raw["q38_weave/intake.py"] = extra.read_bytes()
    need(set(raw) == NAMES and all(b"\r" not in v for v in raw.values()), "source set")
    return raw


def verify(wheel, raw, expected):
    need(wheel.name == WHEEL and digest(wheel.read_bytes()) == expected, "wheel")
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        need(len(names) == len(set(names)) and set(names) == PAYLOAD | {
             DIST+"/WHEEL", DIST+"/RECORD", DIST+"/top_level.txt"} and
             z.read(DIST+"/top_level.txt") == b"q38_weave\n",
             "wheel contents")
        need(set(raw) == NAMES and all(z.read(n) == v for n, v in raw.items()), "payload drift")
        need(z.read(DIST+"/entry_points.txt").decode().splitlines() ==
             ["[vllm.general_plugins]", "q38_weave = q38_weave:register"], "entry point")
        meta = z.read(DIST+"/METADATA").decode().splitlines()
        need("Name: q38-weave" in meta and "Version: "+VERSION in meta and
             not any(m.startswith("Requires-Dist:") for m in meta), "package identity")
        rows = list(csv.reader(io.StringIO(z.read(DIST+"/RECORD").decode())))
        need(len(rows) == len(names) and {x[0] for x in rows} == set(names), "RECORD files")
        for path, key, size in rows:
            if path == DIST+"/RECORD":
                need(not key and not size, "RECORD self")
                continue
            data = z.read(path)
            ref = base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
            need(key == "sha256="+ref and size == str(len(data)), "RECORD")
        return {name:digest(z.read(name)) for name in sorted(PAYLOAD)}


def site_check(site, hashes):
    need(site.resolve(strict=True) == site and set(hashes) == PAYLOAD, "site")
    for f in site.rglob("*"):
        key = f.relative_to(site).as_posix()
        need(not f.is_symlink() and (f.is_dir() or key in hashes or
             (f.parent == site/DIST and f.name in
              {"WHEEL","INSTALLER","RECORD","REQUESTED","top_level.txt","direct_url.json"})), "extra file")
    need(all(digest((site/k).read_bytes()) == v for k,v in hashes.items()), "installation")
    dist, = importlib.metadata.distributions(path=[str(site)])
    ep, = dist.entry_points
    need(dist.version == VERSION and dist.metadata["Name"] == "q38-weave" and
         (ep.group,ep.name,ep.value) == ("vllm.general_plugins","q38_weave","q38_weave:register"),
         "installed metadata")


def build(dest):
    dest.mkdir(mode=0o700)
    raw = sources(PROJECT, HERE/"intake297.py")
    project = (PROJECT/"pyproject.toml").read_bytes()
    need(project.count(b'version = "0.2.1"') == 1, "version")
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        d = Path(tmp)
        (d/"src/q38_weave").mkdir(parents=True)
        for file, data in raw.items():
            (d/"src"/file).write_bytes(data)
        (d/"pyproject.toml").write_bytes(project.replace(b"0.2.1",VERSION.encode()))
        sp.run([sys.executable,"-B","-m","pip","wheel","--no-deps","--no-build-isolation","--no-index",
                "--disable-pip-version-check","--no-cache-dir","--wheel-dir",str(dest),"."],
               env=dict(os.environ,SOURCE_DATE_EPOCH="1798416000",PYTHONHASHSEED="0"),cwd=d,check=True)
    file = dest/WHEEL
    pin = digest(file.read_bytes())
    proof = verify(file, raw, pin)
    sp.run([sys.executable,"-B","-m","pip","install","--no-index","--no-deps","--no-compile",
            "--disable-pip-version-check","--target",str(dest/"site"),str(file)],check=True)
    site_check(dest/"site", proof)
    print(json.dumps(dict(path=str(file), sha256=pin, sources=proof),sort_keys=True))


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
