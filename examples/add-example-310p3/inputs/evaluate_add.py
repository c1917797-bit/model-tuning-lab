#!/usr/bin/env python3
"""Standalone CRC adapter for ops-transformer examples/add_example (Ascend 310P).

Stages (invoked by CRC with cwd = writable candidate copy containing build.sh):
  build    -- run build.sh --pkg --soc=ascend310p --ops=add_exampl
  install  -- install the newest output/*.run op package into the CANN opp vendors dir
  evaluate -- compile runner_add_example.cpp against the installed custom opapi and
              measure each campaign case on the configured device (NPU events),
              verifying exact FP32 equality against CPU elementwise add.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SOC = "ascend310p"
OPS_ARG = "add_example"  # 实际算子目录名；任务书原文 add_exampl 少一个 e，实测产出空包（报告中已记录）
REPEATS = 20
TOOLKIT_CANDIDATES = (
    "/usr/local/Ascend/ascend-toolkit/latest",
    "/usr/local/Ascend/cann-9.2.0",
)


def toolkit() -> Path:
    for p in TOOLKIT_CANDIDATES:
        if Path(p, "bin", "npu-smi").exists() or Path(p, "set_env.sh").exists():
            return Path(p)
    raise FileNotFoundError("CANN toolkit not found in " + ", ".join(TOOLKIT_CANDIDATES))


def cust_paths() -> tuple[Path, Path]:
    """Return (libdir, includedir) of the newest installed custom opapi."""
    tk = toolkit()
    opp = tk / "opp"
    best = None
    for lib in opp.glob("vendors/*/op_api/lib/libcust_opapi.so"):
        key = lib.stat().st_mtime
        if best is None or key > best[0]:
            best = (key, lib)
    if best is None:
        raise FileNotFoundError(f"no installed libcust_opapi.so under {opp}/vendors")
    lib = best[1]
    return lib.parent, lib.parent.parent / "include"


def find_run() -> Path:
    runs = []
    for d in (Path("output"), Path("build_out"), Path(".")):
        runs.extend(p for p in d.glob("*.run") if p.is_file())
    if not runs:
        raise FileNotFoundError("no .run package under ./output or ./build_out (build stage must run first)")
    return sorted(runs, key=lambda p: p.stat().st_mtime)[-1]


def stage_build() -> None:
    subprocess.run(
        ["bash", "build.sh", "--pkg", f"--soc={SOC}", f"--ops={OPS_ARG}"],
        check=True,
    )
    print("built:", find_run())


def stage_install() -> None:
    run = find_run()
    attempts = (["--quiet", "--nox11"], ["--quiet", "--nox11", "--install"])
    last = None
    for flags in attempts:
        proc = subprocess.run(
            ["bash", str(run), *flags],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            timeout=900,
        )
        last = proc
        try:
            cust_paths()
            print("installed:", run.name, "flags:", flags)
            return
        except FileNotFoundError:
            if proc.returncode != 0:
                break
    if last is not None and last.returncode != 0:
        raise RuntimeError(f"install of {run} failed (rc={last.returncode})")
    cust_paths()  # raises with a clear message if still missing
    print("installed:", run.name)


def compile_runner(workdir: Path) -> Path:
    tk = toolkit()
    libdir, incdir = cust_paths()
    src = Path(__file__).resolve().parent / "runner_add_example.cpp"
    exe = workdir / "runner_add_example"
    cmd = [
        "g++", str(src), "-O2", "-std=c++17",
        f"-I{incdir}", f"-I{tk/'include'}",
        f"-L{libdir}", f"-L{tk/'lib64'}",
        "-lcust_opapi", "-lascendcl", "-lnnopbase", "-lc_sec",
        f"-Wl,-rpath={libdir}",
        "-o", str(exe),
    ]
    subprocess.run(cmd, check=True)
    return exe


def stage_evaluate(campaign_path: Path, report_path: Path) -> None:
    campaign = json.loads(Path(campaign_path).read_text(encoding="utf-8"))
    exe = compile_runner(Path.cwd())
    results = []
    for case in campaign["cases"]:
        n = case["input_shape"][0][0]
        proc = subprocess.run(
            [str(exe), str(n), str(REPEATS)], capture_output=True, text=True, timeout=600
        )
        if proc.returncode != 0:
            results.append({
                "case_id": case["case_id"], "passed": False, "elapsed_us": 0.0,
                "error": (proc.stderr or proc.stdout)[-500:],
            })
            continue
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        results.append({
            "case_id": case["case_id"],
            "passed": bool(data["passed"]),
            "elapsed_us": float(data["mean_us"]),
        })
    report = {"operator": campaign["operator"], "cases": results}
    Path(report_path).write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "install", "evaluate"))
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.stage == "build":
        stage_build()
    elif args.stage == "install":
        stage_install()
    else:
        if args.report is None:
            parser.error("evaluate requires --report")
        stage_evaluate(args.campaign, args.report)


if __name__ == "__main__":
    main()
