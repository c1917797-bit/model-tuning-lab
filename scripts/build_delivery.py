"""Audit an inert source archive. Build and verify a single opt-in plugin offline."""
from __future__ import annotations

import argparse
import configparser
from email.parser import BytesParser
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1] / "deliveries"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(folder):
    source = folder / "source"
    manifest = json.loads((folder / "SOURCE.json").read_bytes())
    require(manifest["schema"] == 1 and folder.name == manifest["version"]
            and folder.parent.name == manifest["id"], "archive identity")
    files = {}
    require(source.is_dir() and not source.is_symlink(), "source directory")
    for path in source.rglob("*"):
        require(not path.is_symlink(), "source symlink")
        if path.is_file():
            name = path.relative_to(source).as_posix()
            require(name == "pyproject.toml" or name.endswith(".py"), name)
            files[name] = digest(path.read_bytes())
    require("pyproject.toml" in files and len(files) > 1 and files == manifest["files"],
            "missing, extra or changed source files")
    return manifest


def verify_wheel(wheel, rec):
    expected = {p.removeprefix("src/"): h for p, h in rec["files"].items() if p.endswith(".py")}
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        require(len(names) == len(set(names)), "duplicate wheel file")
        info, = [name.split("/")[0] for name in names if name.endswith(".dist-info/METADATA")]
        code = {p: digest(z.read(p)) for p in names if not p.startswith(info + "/")}
        require(code == expected, "wheel payload differs from archived source")
        metadata = BytesParser().parsebytes(z.read(info + "/METADATA"))
        require(metadata["Version"] == rec["version"] and
                metadata["Name"].lower().replace("-", "_") == rec["plugin"], "package")
        cfg = configparser.ConfigParser(interpolation=None)
        cfg.read_string(z.read(info + "/entry_points.txt").decode())
        require(cfg.sections() == ["vllm.general_plugins"] and
                dict(cfg["vllm.general_plugins"]) == {rec["plugin"]: rec["entry_point"]}, "entry point")
    return digest(wheel.read_bytes())


def build(folder, out):
    rec = read(folder)
    out = out.resolve()
    require(not out.is_relative_to(ROOT.resolve()), "build outside deliveries/")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        staging = Path(work)
        src = staging / "code"
        shutil.copytree(folder / "source", src)
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-index",
                        "--no-deps", "--no-build-isolation", "--wheel-dir", str(staging), str(src)],
                       check=True, env=dict(os.environ, SOURCE_DATE_EPOCH="1704067200"))
        wheel, = staging.glob("*.whl")
        sha = verify_wheel(wheel, rec)
        dest = out / wheel.name
        with dest.open("xb") as target:
            target.write(wheel.read_bytes())
        print(sha, dest)
        print("Verified source and entry point. Identical original wheel:",
              sha == rec["original_wheel_sha256"] if rec["original_wheel_sha256"] else "unknown")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", help="example: hypic-prefix/0.2.0.dev1")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--out", type=Path, help="build to a fresh directory")
    group.add_argument("--verify-wheel", type=Path)
    args = parser.parse_args()
    known = {p.parent.relative_to(ROOT).as_posix(): p.parent for p in ROOT.glob("*/*/SOURCE.json")}
    if args.archive is None:
        if args.out or args.verify_wheel:
            parser.error("choose an archive")
        require(known, "no archives")
        for key, folder in sorted(known.items()):
            print(key, read(folder)["scope"])
        return
    if args.archive not in known:
        parser.error("unknown archive")
    folder = known[args.archive]
    rec = read(folder)
    if args.out:
        build(folder, args.out)
    elif args.verify_wheel:
        print(verify_wheel(args.verify_wheel, rec), args.verify_wheel)
    else:
        print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
