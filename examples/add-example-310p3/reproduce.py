"""Verify the frozen AddExample example or run a fresh two-build comparison."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid

HERE = Path(__file__).resolve().parent
REVISION = "8fc72845036185b5b24fc6769a7e87c924301421"
OP = Path("examples/add_example")
DEF = OP / "op_host/add_example_def.cpp"
TILING = OP / "op_host/add_example_tiling.cpp"
PORT_SHA = "a06fbbcdbfd66c69f7b44057adac7829ede6429bb300fc4d68a18e6da62d2d21"
BASE_SHA = "5b88c6d70e0cf2271b13ea1ac6e681dc49c99ac89ba0d45995fb2ebbf4a3497f"
WINNER_SHA = "542cb3bed1fe9194d4f6f6bb9bc2da3fc7960f662dfe21c9e7ab25428a8e7af5"
TOOLKIT = Path("/usr/local/Ascend/ascend-toolkit/latest")
VENDOR = TOOLKIT / "opp/vendors/custom_transformer"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def pins(adapter):
    tree = ast.parse(adapter.read_bytes())
    node, = [n for n in tree.body if isinstance(n, ast.Assign)
             and getattr(n.targets[0], "id", None) == "PINS"]
    return ast.literal_eval(node.value)


def verify(case=HERE):
    for line in (case / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(sha(case / name) == digest, f"changed case file: {name}")
    inputs = case / "inputs"
    spec = json.loads((inputs / "campaign.json").read_bytes())
    adapter = inputs / spec["adapter"]
    require(sha(adapter) == spec["adapter_sha256"], "adapter hash mismatch")
    for name, digest in pins(adapter).items():
        if name != "profile_runner":
            require(sha(inputs / name) == digest, f"changed adapter dependency: {name}")
    return [c["case_id"] for c in spec["cases"]]


def call(*args, cwd):
    subprocess.run(args, cwd=cwd, check=True)


def apply(directory, patch):
    for flags in (["--check"], []):
        call("git", "-c", "core.autocrlf=false", "apply", *flags, HERE / patch, cwd=directory)


def patch_source(directory, winner):
    if sha(directory / DEF) != PORT_SHA:
        apply(directory, "enable-310p.patch")
    require(sha(directory / DEF) == PORT_SHA, "unexpected host registration")
    require(sha(directory / TILING) == BASE_SHA, "unexpected baseline tiling")
    if winner:
        apply(directory, "winner.patch")
        require(sha(directory / TILING) == WINNER_SHA, "selected tiling hash mismatch")


def check_source(source):
    # Test the two exact upstream blobs in isolation, regardless of local edits.
    with tempfile.TemporaryDirectory() as temp:
        dest = Path(temp)
        call("git", "init", "-q", cwd=dest)
        (dest / DEF).parent.mkdir(parents=True)
        for file in (DEF, TILING):
            blob = subprocess.check_output(["git", "show", f"{REVISION}:{file.as_posix()}"],
                                           cwd=source)
            (dest / file).write_bytes(blob)
        patch_source(dest, True)


def pin_local_runner(directory):
    """Update only a fresh copy. The official reference must be sealed separately."""
    adapter = directory / "profile_adapter.py"
    spec = directory / "campaign.json"
    old = pins(adapter)["profile_runner"].encode()
    new = sha(directory / "profile_runner").encode()
    data = adapter.read_bytes()
    require(data.count(old) == 1, "ambiguous executable pin")
    adapter.write_bytes(data.replace(old, new))
    campaign = json.loads(spec.read_bytes())
    campaign["adapter_sha256"] = sha(adapter)
    spec.write_bytes((json.dumps(campaign, indent=2) + "\n").encode())
    for name, digest in pins(adapter).items():
        require(sha(directory / name) == digest, f"new run pin mismatch: {name}")


def build_profiler(inputs):
    lib = VENDOR / "op_api/lib"
    call("g++", "profile_runner.cpp", "-O2", "-std=c++17",
         f"-I{lib.parent / 'include'}", f"-I{TOOLKIT / 'include'}",
         f"-L{lib}", f"-L{TOOLKIT / 'lib64'}", "-lcust_opapi", "-lascendcl",
         "-lnnopbase", "-lc_sec", f"-Wl,-rpath={lib}", "-o", "profile_runner", cwd=inputs)
    pin_local_runner(inputs)


def check_measurement(report, summary, ids):
    rows = json.loads(report.read_bytes())["cases"]
    capture = json.loads(summary.read_bytes())
    require([r["case_id"] for r in rows] == ids and
            all(r["passed"] is True and 0 < r["elapsed_us"] < float("inf") for r in rows),
            "failed or incomplete event measurements")
    require(capture["report_sha256"] == sha(report) and capture["report"] == report.name,
            "profile attached to another report")
    require([f"fp32-{r['N']}" for r in capture["cases"]] == ids and
            all(r["samples"] == 20 for r in capture["cases"]), "incomplete capture")
    return [r["elapsed_us"] for r in rows]


def compare(source, root, ids):
    require(sys.platform.startswith("linux") and TOOLKIT.is_dir(), "requires Linux and CANN")
    for binary in ("msprof", "g++", "bash"):
        require(shutil.which(binary), f"missing {binary}")
    require(not any(c.isspace() for c in str(root)), "use a run path without spaces")
    for protected in (HERE.parents[1], source):
        require(root != protected and protected not in root.parents, "use a separate run directory")
    for lib in (TOOLKIT / "opp/vendors").glob("*/op_api/lib/libcust_opapi.so"):
        require(lib.parent.parent.parent == VENDOR, "another custom operator vendor is present")
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.environ.update(ASCEND_VISIBLE_DEVICES="0", PYTHONDONTWRITEBYTECODE="1")
    inputs = root / "inputs"
    inputs.mkdir()
    for item in ("campaign.json", "evaluate_add.py", "runner_add_example.cpp",
                 "profile_adapter.py", "profile_runner.cpp"):
        shutil.copyfile(HERE / "inputs" / item, inputs / item)
    crc = root / "workflow/crc-campaign"
    (crc / "reports").mkdir(parents=True)
    (root / "profiles").mkdir()
    results = {}
    for label in ("baseline", "winner"):
        ident = uuid.uuid4().hex
        build = root / ident
        print(f"{label}: {ident}", flush=True)
        call("git", "-c", "core.autocrlf=false", "clone", "--no-checkout", "--no-hardlinks",
             source, build, cwd=root)
        call("git", "-c", "core.autocrlf=false", "checkout", "--detach", REVISION, cwd=build)
        patch_source(build, label == "winner")
        shutil.copytree(build / OP, crc / "snapshots" / ident / OP)
        report = crc / "reports" / f"{ident}-1.json"
        campaign = inputs / "campaign.json"
        call(sys.executable, inputs / "evaluate_add.py", "build", "--campaign", campaign, cwd=build)
        packages = [f for p in (build / "build_out", build / "output", build)
                    for f in p.glob("*.run") if f.is_file()]
        require(len(packages) == 1, "expected one freshly built .run package")
        call("bash", packages[0], "--quiet", "--nox11", cwd=build)
        libraries = list((TOOLKIT / "opp/vendors").glob("*/op_api/lib/libcust_opapi.so"))
        require(len(libraries) == 1 and libraries[0].samefile(VENDOR / "op_api/lib/libcust_opapi.so"),
                "use an isolated CANN environment with only custom_transformer")
        os.environ["ASCEND_CUSTOM_OPP_PATH"] = str(VENDOR)
        if label == "baseline":
            build_profiler(inputs)
        call(sys.executable, inputs / "profile_adapter.py", "evaluate", "--campaign", campaign,
             "--report", report, cwd=build)
        summary = root / "profiles" / report.stem / "summary.json"
        times = check_measurement(report, summary, ids)
        result = dict(id=ident, event_mean_us=dict(zip(ids, times)),
                      package_sha256=sha(packages[0]), tiling_sha256=sha(build / TILING),
                      report_sha256=sha(report), summary_sha256=sha(summary))
        (root / f"{label}.json").write_text(json.dumps(result, indent=2) + "\n")
        results[label] = times
    print("case,baseline_event_us,winner_event_us,change_percent")
    for key, before, after in zip(ids, results["baseline"], results["winner"]):
        print(f"{key},{before},{after},{100 * (after / before - 1):.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="local ops-transformer Git repository")
    parser.add_argument("--install-pair", type=Path, metavar="NEW_RUN_DIR",
                        help="build, install and measure both versions on isolated device 0")
    args = parser.parse_args()
    if args.install_pair and not args.source:
        parser.error("--install-pair requires --source")
    try:
        ids = verify()
        print("Case files and pinned source dependencies verified.", flush=True)
        if args.source:
            source = args.source.resolve(strict=True)
            check_source(source)
            print("Both patches match the recorded host sources.", flush=True)
            if args.install_pair:
                compare(source, args.install_pair.resolve(), ids)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
