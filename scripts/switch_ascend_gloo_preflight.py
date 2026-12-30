"""Linux-only CPU check of the actual TP4 Gather. Never launches a model or service."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import sysconfig
import tempfile
import time

TP = 4
LOOPBACK = dict(GLOO_SOCKET_IFNAME="lo", GLOO_DEVICE_TRANSPORT="TCP", TORCH_GLOO_LAZY_INIT="0")
WORKER_FAILURES = {31: "import", 32: "runtime_or_gloo", 33: "os_or_affinity", 34: "trace_contract"}
WORKER_FAILURES[35] = "user_site"
LAYOUT = dict(
    tp=TP,
    dtype="BF16",
    num_key_value_heads=4,
    head_dim=2,
    linear_num_key_heads=4,
    linear_num_value_heads=8,
    linear_key_head_dim=2,
    linear_value_head_dim=3,
    linear_conv_kernel_dim=4,
)


def require_loopback():
    if sys.platform != "linux" or Path("/sys/class/net/lo/type").read_text().strip() != "772":
        raise RuntimeError("Linux loopback required")


def _environment():
    # No inherited rendezvous, accelerator autoload, preload or Python path.
    return dict(
        LOOPBACK,
        PATH=os.defpath,
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )


class UserSiteError(RuntimeError):
    pass


def _standard_user_site():
    # Do not let HOME, PYTHONUSERBASE or an activated environment select user code.
    import pwd

    uid = os.getuid()
    if uid != os.geteuid() or os.getgid() != os.getegid():
        raise UserSiteError
    home = Path(pwd.getpwuid(uid).pw_dir)
    path = sysconfig.get_path("purelib", "posix_user", vars={"userbase": str(home / ".local")})
    return Path(path), uid


def _checked_site(user_site):
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        raise UserSiteError
    try:
        expected, uid = _standard_user_site()
        if not expected.is_absolute() or user_site != str(expected):
            raise UserSiteError

        def verify(path, kind):
            info = path.lstat()
            if (
                not kind(info.st_mode)
                or info.st_uid not in (0, uid)
                or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
            ):
                raise UserSiteError

        for path in (*reversed(expected.parents), expected):
            verify(path, stat.S_ISDIR)
        for package in ("torch", "torch/distributed", "numpy"):
            verify(expected / package, stat.S_ISDIR)
            verify(expected / package / "__init__.py", stat.S_ISREG)
    except (OSError, KeyError) as exc:
        raise UserSiteError from exc
    return user_site


def _packages(user_site):
    # -S plus plain sys.path entries, never site.addsitedir or .pth processing.
    if user_site is not None:
        return [_checked_site(user_site)]
    local = Path(sys.executable).parent.parent / "lib" / ("python%d.%d" % sys.version_info[:2])
    return [
        str(local / "site-packages"),
        sysconfig.get_path("purelib"),
        sysconfig.get_path("platlib"),
    ]


def exercise(join, rpc):
    """Split known logical tensors before the collective. Compare raw bits after merging."""
    import torch

    lane = join.lane
    key = torch.arange(40, device="cpu").reshape(1, 4, 5, 2).bfloat16()
    conv = torch.arange(120, device="cpu").reshape(1, 40, 3).bfloat16()
    recurrent = torch.arange(48, dtype=torch.float32, device="cpu").reshape(1, 8, 2, 3) / 13
    expected = dict(key=key, value=-key, conv=conv, recurrent=recurrent)
    local = key.chunk(TP, 1)[lane]
    full = dict(key=local, value=-local)
    linear = dict(
        conv=torch.cat([part.chunk(TP, 1)[lane] for part in conv.split((8, 8, 24), 1)], 1),
        recurrent=recurrent.chunk(TP, 1)[lane],
    )
    actual = join(full, kind="full_attention", index=0, length=5)
    try:
        join(full, kind="full_attention", index=int(lane == 2), length=5)
    except ValueError as exc:
        if "drift before gather" not in str(exc):
            raise
    else:
        raise ValueError("accepted inconsistent layers")
    actual.update(join(linear, kind="linear_attention", index=1, length=5))
    fingerprints = {k: rpc.trace._fingerprint(v) for k, v in actual.items()}
    if join.frame != 2 or fingerprints != {
        k: rpc.trace._fingerprint(v) for k, v in expected.items()
    }:
        raise ValueError("state drift")
    return rpc._digest(fingerprints)


def _worker(lane, folder, seconds, user_site=None):
    require_loopback()
    if not (
        sys.flags.isolated
        and sys.flags.no_site
        and 0 <= lane < TP
        and all(os.environ.get(k) == v for k, v in _environment().items())
    ):
        raise RuntimeError("isolated worker required")
    signal.alarm(seconds)
    cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpus[lane % len(cpus)]})
    sys.path.extend([str(Path(__file__).resolve().parent), *_packages(user_site)])
    sys.modules["torch_npu"] = None
    import torch
    import torch.distributed as dist
    import switch_ascend_trace_rpc as rpc

    torch.set_num_threads(1)
    if not dist.is_gloo_available():
        raise RuntimeError("Gloo unavailable")
    timeout = timedelta(seconds=seconds)
    store = dist.FileStore(str(folder / "rendezvous"), TP)
    store.set_timeout(timeout)
    dist.init_process_group("gloo", store=store, rank=lane, world_size=TP, timeout=timeout)
    try:
        with torch.inference_mode():
            join = rpc.Gather(dist.group.WORLD, lane, LAYOUT, rpc._digest("cpu-gloo-tp4"))
            state = exercise(join, rpc)
    finally:
        dist.destroy_process_group()
    if dist.is_initialized() or sys.modules.get("torch_npu") is not None:
        raise RuntimeError("worker isolation or teardown failed")
    return dict(
        lane=lane, pid=os.getpid(), state=state, torch=str(torch.__version__), pins=rpc.pins()
    )


def _check_rows(rows, pids):
    if len(rows) != TP or len(set(pids)) != TP or len(pids) != TP:
        raise ValueError("missing workers")
    for lane, row in enumerate(rows):
        if (
            row["lane"] != lane
            or row["pid"] != pids[lane]
            or any(row[k] != rows[0][k] for k in ("state", "torch", "pins"))
        ):
            raise ValueError("worker disagreement")
    return {k: rows[0][k] for k in ("state", "torch", "pins")}


class WorkerFailure(RuntimeError):
    pass


def _collect(folder, seconds, user_site=None):
    jobs = []
    deadline = time.monotonic() + seconds
    try:
        for lane in range(TP):
            if time.monotonic() >= deadline:
                raise TimeoutError
            jobs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        "-S",
                        "-B",
                        str(Path(__file__).resolve()),
                        "--worker",
                        str(lane),
                        str(folder),
                        "--timeout-s",
                        str(seconds),
                        *(["--user-site", user_site] if user_site is not None else []),
                    ],
                    env=_environment(),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            )
        while True:
            codes = [p.poll() for p in jobs]
            if time.monotonic() >= deadline:
                raise TimeoutError
            for code in codes:
                if code not in (0, None):
                    raise WorkerFailure(WORKER_FAILURES.get(code, "worker_exit"))
            if None not in codes:
                break
            time.sleep(0.05)
        rows = [json.loads((folder / str(i)).read_text()) for i in range(TP)]
        return _check_rows(rows, [p.pid for p in jobs])
    finally:
        for p in jobs:
            if p.poll() is None:
                p.kill()
        for p in jobs:
            p.wait(timeout=2)


def run(seconds, user_site=None):
    if type(seconds) is not int or not 1 <= seconds <= 120:
        raise ValueError("timeout must be 1..120 seconds")
    report = dict(scope="offline_cpu", device_evidence=False, performance_measured=False)
    try:
        require_loopback()
    except (OSError, RuntimeError):
        return dict(report, status="unavailable", reason="linux_loopback_required")
    try:
        if user_site is not None:
            _checked_site(user_site)
        with tempfile.TemporaryDirectory() as folder:
            result = _collect(Path(folder), seconds, user_site)
    except UserSiteError:
        return dict(report, status="failed", reason="user_site")
    except TimeoutError:
        return dict(report, status="timeout")
    except WorkerFailure as exc:
        return dict(report, status="failed", reason=str(exc))
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        return dict(report, status="failed", reason=type(exc).__name__)
    return dict(
        report,
        status="passed",
        tp=TP,
        backend="gloo",
        interface="lo",
        user_site_checked=user_site is not None,
        frames=2,
        drift_rejected=True,
        released=True,
        **result,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout-s", type=int, default=60)
    parser.add_argument("--user-site", help="explicit current Linux user package directory")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.timeout_s <= 120:
        parser.error("timeout must be 1..120 seconds")
    if args.worker:
        lane, folder = int(args.worker[0]), Path(args.worker[1])
        try:
            result = _worker(lane, folder, args.timeout_s, args.user_site)
        except UserSiteError:
            return 35
        except ImportError:
            return 31
        except RuntimeError:
            return 32
        except OSError:
            return 33
        except ValueError:
            return 34
        with (folder / str(lane)).open("x") as out:
            json.dump(result, out)
        return 0
    report = run(args.timeout_s, args.user_site)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
