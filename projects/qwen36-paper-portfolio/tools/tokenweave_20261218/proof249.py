"""Read the independent per-worker receipts from a default q38_weave 0.2.1 install.

The controller owns the launch environment and any post-exit archival copy.
When archived is provided the original TMPDIR is a lexical identity only.
"""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from ranks173 import check, verify_steps


# SHA256 of canonical JSON for the seven .py hashes from the 0.2.1 wheel,
# the native source pins in vtc22, and the two valid pack38 conversion lists.
MODULES = "5d351b31c632f663191e2a310e1bf58c8124fdfbc5d28e59f473f080b8a51129"
NATIVE = "aa3d73c16dbcc70a1618607e48e70631beab17cb9fdc2c37c6d550c1794d9a8c"
PROOFS = {
    "": "329f5577393df984d27a004b374cf40a30b826ef2dbe8888020349d826265a94",
    "language_model.": "40b445726fe07f11117eed53b5dee26b174fecd5959d3fe1941831252ceff11a",
}
ACTIVATION = re.compile(r"q38_weave 0\.2\.1 max_model_len=(\d+) pid=(\d+) dir=([^\r\n]*?[/\\]q38_weave)(?=\s|\x1b|$)")


def tag(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def folder(path):
    check(path.is_dir() and not path.is_symlink() and path.resolve(strict=True) == path, "receipt directory")
    if os.name == "posix":
        check(not path.stat().st_mode & 0o077, "private directory")
    return path


def contents(path):
    check(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1, "receipt file")
    return path.read_bytes()


def locate(root, k, log, tmpdir, archived):
    tmp = root/"tmp" if tmpdir is None else Path(tmpdir)
    check(tmp.is_absolute() and ".." not in tmp.parts, "TMPDIR")
    if archived is None:
        source = folder(tmp)
    else:
        source = folder(Path(archived))
        check(source != root and source.is_relative_to(root), "archive scope")
    starts = ACTIVATION.findall(log)
    check(len(starts) == log.count("q38_weave 0.2.1 max_model_len=") == 4, "four activations")
    workers = {}
    for limit, pid, path in starts:
        name = Path(path).parent.name
        check(int(limit) == 1024*k+512 and int(pid) > 0 and
              re.fullmatch(r"q38-weave-[a-z0-9_]{8}", name) and
              path == str(tmp/name/"q38_weave"), "default worker path or profile")
        check(int(pid) not in workers and name not in workers.values(), "reused worker or directory")
        workers[int(pid)] = name
    check({d.name for d in source.glob("q38-weave-*")} == set(workers.values()), "unbound temporary directory")
    check(not (root/"q38_weave").exists() and not (root/"q38_resident38").exists(), "explicit plugin directory")
    return {pid:folder(source/name) for pid,name in workers.items()}


def workspace(log, k, mode, pids):
    check("weave-post-guard241" not in log, "observer")
    if mode == "verify" or k == 32:
        name = "weave-oracle-workspace" if mode == "verify" else "weave-stream-workspace"
        other = "weave-stream-workspace" if mode == "verify" else "weave-oracle-workspace"
        check(log.count(name+" 495452160") == 4 and other not in log and "weave-post-guard" not in log,
              "profile workspace")
        return []
    check("weave-stream-workspace" not in log and "weave-oracle-workspace" not in log, "measure profile")
    rows = [json.loads(line.split("weave-post-guard ", 1)[1])
            for line in log.splitlines() if "weave-post-guard " in line]
    check(len(rows) == 4 and {m["pid"] for m in rows} == set(pids)
          and all(m["probe"] == 945 << 20 and m["before"] >= 953 << 20 and
                  m["before"] > m["during"] < m["released"] for m in rows), "post-graph receipt")
    return sorted(rows, key=lambda x:x["pid"])


def workers(root, k, files, mode="measure", *, tmpdir=None, archived=None):
    """Audit only completed services. Caller also checks exit, argv, env, inputs and package installation."""
    root = Path(root)
    check(root.resolve(strict=True) == root and k in (32, 64) and mode in ("measure","verify"), "scope")
    modules = {key:value for key,value in files.items() if key.endswith(".py")}
    check(tag(modules) == MODULES, "installed 0.2.1 modules")
    log = "\n".join(contents(root/("server."+x)).decode(errors="replace") for x in ("stdout","stderr"))
    paths = locate(root, k, log, tmpdir, archived)
    layers = [i for i in range(64) if i % 4 != 3]
    steps = None
    ranks = {}
    for pid, base in paths.items():
        plugin = folder(base/"q38_weave")
        vtc = folder(plugin/"vtc22")
        vfile, = vtc.iterdir()
        raw = contents(vfile)
        head, bound, *events = map(json.loads, raw.splitlines())
        i = head["rank"]
        check(type(i) is int and i in range(4) and i not in ranks and vfile.name == f"vtc22-{i}.jsonl"
              and head["event"] == "init" and head["mode"] == mode and head["pid"] == pid
              and head["logical"] == i and head["physical"] == i+2 and tag(head["native"]) == NATIVE
              and re.search(r"Worker_TP%d pid=%d\b" % (i,pid), log)
              and bound == dict(event="bound",rank=i,layers=layers), "worker identity")
        proj = plugin/f"rank-{i}.jsonl"
        check(set(plugin.iterdir()) == {vtc, proj}, "projection layout")
        data = contents(proj)
        meta, *projections = map(json.loads, data.splitlines())
        check(meta["pid"] == pid and meta["rank"] == i and meta["physical"] == i+2
              and meta["verify"] is (mode == "verify") and meta["restore"] == "select"
              and meta["buffers"] == (12 if k == 64 and mode == "measure" else 6)
              and projections, "projection identity or missing hit")
        loaded = dict(vtc22=head["sha"],tw_live=meta["source"],tw_stream=meta["reference"],
                      tw_capture=meta["capture"],tw_lean=meta["core"])
        hashes = {vfile.name:sha256(raw).hexdigest(),proj.name:sha256(data).hexdigest()}
        expected = {plugin}
        if k == 64:
            resident = folder(base/"q38_resident38")
            expected.add(resident)
            weight, = resident.iterdir()
            buf = contents(weight)
            m = json.loads(buf)
            check(weight.name == f"rank-{i}.json" and m["source"] == loaded["tw_live"] and m["mode"] == mode
                  and m["rank"] == i and m["pid"] == pid and m["physical"] == i+2
                  and m["tp"] == 4 and m["versions"] == ["0.30.0","0.30.0"] and m["dtype"] == "bfloat16"
                  and m["weights"] == m["exact_roundtrips"] == m["restored_storages_released"] ==
                  m["source_storages_released"] == len(m["proof"]) == 173 and m["checked_aliases"] is True
                  and tag(m["proof"]) == m["proof_sha256"] == PROOFS[m["prefix"]], "resident weights")
            hashes[weight.name] = sha256(buf).hexdigest()
            loaded["pack38"] = m["packer"]
        check(set(base.iterdir()) == expected and
              all(h == modules[f"q38_weave/{key}.py"] for key,h in loaded.items()), "worker payload")
        current = verify_steps(events, projections, layers, i, mode)
        check(steps is None or steps == current, "cross-rank events")
        steps = current
        direct = sum(len(e["hits"]) for e in events)
        check(direct > 0, "no VTC hit")
        fallback = Counter()
        for e in events:
            fallback.update(e["fallback"])
        ranks[i] = dict(rank=i, physical=i+2, pid=pid, direct_calls=direct,
                        fallback=dict(fallback), projection_rows=[p["n"] for p in projections],
                        resident=173 if k == 64 else 0, temp_name=base.name, receipts_sha256=hashes)
    rows = [ranks[i] for i in range(4)]
    pids = [r["pid"] for r in rows]
    return dict(pids=pids, mixed_events=len(events), direct_calls=sum(r["direct_calls"] for r in rows),
                projection_rows=rows[0]["projection_rows"], resident=sum(r["resident"] for r in rows),
                input_checks=4*sum(p.get("input_checks",0) for p in projections),
                output_checks=4*sum(p.get("checks",0) for p in projections), scored_case_attribution=False,
                ranks=rows, loaded_sha256=loaded, native_sha256=head["native"], release_modules_sha256=MODULES,
                markers=workspace(log, k, mode, pids))
