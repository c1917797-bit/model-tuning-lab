"""Verify a wheel over an existing upstream host in a disposable virtualenv."""
import argparse
import configparser
import hashlib
from importlib import metadata, util
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def fingerprint():
    parts = {}
    for module in ("vllm", "vllm_ascend"):
        pkg = metadata.distribution(module)
        path = Path(util.find_spec(module).origin).resolve().parent
        h = hashlib.sha256()
        files = 0
        for p in sorted(path.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            h.update(p.relative_to(path).as_posix().encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
            files += 1
        require(files > 0, "empty upstream package")
        parts[module] = dict(path=str(path), version=pkg.version, files=files, sha256=h.hexdigest(),
                             entries=sorted((e.group, e.name, e.value) for e in pkg.entry_points))
    return parts


def check_wheel(whl):
    with zipfile.ZipFile(whl) as z:
        names = z.namelist()
        require(z.testzip() is None and len(names) == len(set(names)), "bad zip")
        info, = [p.split("/")[0] for p in names if p.endswith(".dist-info/METADATA")]
        require(info.startswith("hypic_ascend-"), "distribution")
        require(b"Requires-Dist:" not in z.read(info + "/METADATA"), "unexpected installation dependency")
        for p in names:
            require(".." not in p.split("/") and "\\" not in p
                    and (p.startswith("hypic_ascend/") and p.endswith(".py")
                         or p.startswith(info + "/")), f"foreign wheel file: {p}")
        cp = configparser.ConfigParser()
        cp.read_string(z.read(info + "/entry_points.txt").decode())
        require({g:dict(cp[g]) for g in cp.sections()} == {
            "vllm.general_plugins": {"hypic_ascend": "hypic_ascend.plugin:register"},
            "console_scripts": {"hypic-ascend": "hypic_ascend.cli:main"}}, "unexpected entry")
    return {"wheel_sha256":hashlib.sha256(whl.read_bytes()).hexdigest(),
            "files":len(names), "python_files":sum(n.endswith(".py") for n in names)}


def probe():
    from vllm.plugins import load_general_plugins
    from vllm_ascend.worker.worker import NPUWorker
    from hypic_ascend.plugin import register
    before = NPUWorker.load_model
    load_general_plugins()
    after = NPUWorker.load_model
    register()
    enabled = os.environ["HYPIC_ENABLE"] == "1"
    if enabled:
        require(getattr(after, "_hypic_ascend", None) == "0.30.0" and hasattr(after, "__wrapped__"),
                "host did not activate worker hook")
        require(after.__wrapped__.__module__.startswith("vllm_ascend."), "unknown wrapped worker")
    else:
        require(after is before and not hasattr(after,"_hypic_ascend"), "OFF modified worker")
    require(NPUWorker.load_model is after, "duplicate wrapping")
    print(json.dumps({"enabled":enabled, "registered":hasattr(after, "_hypic_ascend"),
                      "once":True, "owner":after.__module__}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.probe:
        return probe()
    require(sys.prefix != sys.base_prefix and Path(sys.prefix).is_relative_to(Path.cwd()),
            "run in an empty disposable virtualenv under the current directory")
    require(util.find_spec("hypic_ascend") is None, "preexisting plugin")
    before = fingerprint()
    result = check_wheel(args.wheel)
    print("verified upstream and archive", flush=True)
    pip = [sys.executable, "-m", "pip", "--disable-pip-version-check"]
    subprocess.run(pip + ["install","--no-deps","--no-index",str(args.wheel)], check=True)
    pkg = metadata.distribution("hypic-ascend")
    require(Path(pkg.locate_file("hypic_ascend")).resolve().is_relative_to(Path(sys.prefix).resolve()),
            "plugin not in this disposable environment")
    require(before == fingerprint(), "install changed host")
    result["checks"] = []
    for value in ("0","1"):
        output = subprocess.check_output([sys.executable, str(Path(__file__).resolve()), str(args.wheel), "--probe"],
                                         env=dict(os.environ,HYPIC_ENABLE=value), text=True)
        result["checks"].append(json.loads(output.splitlines()[-1]))
        print(result["checks"][-1], flush=True)
    subprocess.run(pip + ["uninstall","-y","hypic-ascend"],check=True)
    subprocess.run([sys.executable,"-c",
                    "from importlib.util import find_spec; import sys; sys.exit(find_spec('hypic_ascend') is not None)"],
                   check=True)
    require(before == fingerprint(), "uninstall changed host")
    result.update(host=before, unchanged=True, uninstalled=True)
    with open("installation-proof.json", "x") as f:
        json.dump(result, f, indent=2)
    print("PASS host first, opt-in single hook, clean removal")


if __name__ == "__main__":
    main()
