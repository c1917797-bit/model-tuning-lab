"""Recheck one finished S38 TP4 verify owner. No service or device is started.

python3 -B proof38.py "$D/tw26c64" "$S" "$owner" "$report" \
    [--lists "$listing_dir"] [--reports "$fresh_directory"]

The report must be the unaltered stdout of stack64_budget22.py audit.
By default the full .evidence listing is beside that report. Keep this
script next to oracle38.py, pack33.py and select37.py. Supply the original
long26 helpers on PYTHONPATH if they are not in the same directory.
Exit 2 retains a real HTTP mismatch even when all sampled boundaries pass.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType

import long26 as c
import oracle38 as o
from oracle38 import digest, read, require

GENERATOR = "10380846f5a36b970b8248208f7f2c136a1ab5eab864dc11ec7573d40cf0344c"
MANIFEST = "50d4219b683fb8448987aabdfad89187b79a136d13647bf73aa7a390f704867c"
LIVE = "c4e35f336cbabc98eb58ef8f503f093b8ba85c97dea2c82abadbb1923fa5049d"
PACKER = "f09b086534b5e8106b3f402c9be6f323c75ce5b9b9c2bd3f427a6dd97fea488b"
BUDGET = "fc937efe211d38c03cc45a1ee35fbf931283e684c8c0a556e4861910f8c80d22"
LONG = "32523f2edea1a3f0a330c7636e907fe5b667733da671cbb300f50a86277926af"
SITE = {**c.SITE, "tw_live.py": LIVE}

# Rebind the current verification only. The older layout geometry and its
# original rank receipts still go through their own pinned verifier.
bind = c.review.bind
q64 = c.review.q64
proof = bind(c.proof, _proof=bind(c.guard.proof, SITE=SITE))
_project = bind(q64.projection_worker, SITE=SITE)
reopen = bind(q64.reopen, SITE=SITE, projection_worker=_project)
receipt = bind(q64.receipt, SITE=SITE, reopen=reopen)
projection = bind(q64.projection, receipt=receipt)
_review = bind(c.review.inspect, SITE=SITE, receipt=receipt, reopen=reopen)
coverage = bind(c.coverage, SITE=SITE, _review=_review)


def deployment(parent, site):
    """Regenerate the child in memory, then check every file on disk."""
    require(digest(read(Path(c.__file__)).replace(b"\r\n", b"\n")) == LONG
            and digest(read(Path(o.__file__)).replace(b"\r\n", b"\n")) == GENERATOR,
            "changed generator or coverage")
    result = o.deploy(parent, site, False)
    require((result["manifest"], result["live"], result["packer"]) ==
            (MANIFEST, LIVE, PACKER), "unexpected S38 deployment")
    old = json.loads(read(parent/o.MANIFEST, o.PARENT))
    doc = json.loads(read(site/o.MANIFEST, MANIFEST))
    require(len(SITE) == 5 and all(old["files"][k] == c.SITE[k] and doc["files"][k] == SITE[k]
                                    for k in SITE)
            and {k for k in old["files"] if old["files"][k] != doc["files"][k]} == {"tw_live.py"}
            and doc["files"]["vtc22_audit.py"] == c.guard.AUDIT, "different parent or extra change")
    return dict(doc, manifest_sha256=MANIFEST)


def loader():
    body = o.select37.render("pack", read(o.HERE/"pack33.py"))
    require(digest(body) == PACKER, "unexpected layout policy")
    module = ModuleType("pack38_verify")
    exec(compile(body, "<pack38_verify>", "exec"), vars(module))
    return module


def resident(owner, pids, *, role="candidate", mode="verify"):
    """Tie loader receipts to the four projection or free-observer PIDs in rank order."""
    require((role, mode) in (("candidate", "verify"), ("Bobs", "measure")),
            "unexpected resident role or mode")
    require(len(pids) == len(set(pids)) == 4 and all(type(i) is int and i > 0 for i in pids),
            "expected four distinct workers")
    root = owner/role
    require(not root.is_symlink() and root.is_dir(), "invalid resident arm")
    folder = root/"q38_resident38"
    paths = [folder/f"rank-{i}.json" for i in range(4)]
    require(not folder.is_symlink() and folder.is_dir() and set(folder.iterdir()) == set(paths),
            "resident receipt inventory")
    pack = loader()
    ranks = []
    for rank, path in enumerate(paths):
        raw = read(path)
        doc = json.loads(raw)
        require(type(doc["pid"]) is int and type(doc["physical"]) is int and
                (doc["rank"], doc["physical"], doc["pid"], doc["mode"], doc["source"], doc["packer"])
                == (rank, rank+2, pids[rank], mode, LIVE, PACKER), "resident worker identity")
        # This checks all 173 active names, byte counts, storage release
        # flags, round-trip bits, protected names and the allocator counters.
        pack.verify_receipt(doc)
        require(doc["weights"] == 173 and len(doc["protected_formats"]) == 131
                and doc["role_counts"] == dict(o=63, g=63, d=0, q=0, qz=47),
                "resident projection roles")
        ranks.append(dict(rank=rank, physical=rank+2, pid=pids[rank], sha256=digest(raw),
                          proof_sha256=doc["proof_sha256"], memory=doc["memory"],
                          exact_roundtrips=doc["exact_roundtrips"]))
    return ranks


def replay(parent, site, owner, report, lists):
    """Rebuild the full baseline and candidate from the original audit-only CLI."""
    base = parent.parent
    wrapper = base/"tw22paper"/"stack64_budget22.py"
    read(wrapper, BUDGET)
    cmd = [sys.executable, "-B", str(wrapper), "audit", "--deploy", str(site),
           "--manifest-sha256", MANIFEST, "--mode", "verify", "--helpers", str(base/"pressure02"),
           "--frozen", str(base/"natural-q64.QArrOr70"/"private"/"frozen.json"),
           "--lists", str(lists), "--owner", str(owner)]
    run = subprocess.run(cmd, cwd=site, stdout=subprocess.PIPE)
    payload = read(report)
    require(run.returncode in (0, 2) and run.stdout == payload, "SSE or budget audit drift")
    result = json.loads(payload)
    require(result["mode"] == "verify" and result["owner"] == owner.name and
            result["verify_budget"]["source"]["manifest_sha256"] == MANIFEST
            and result["manifest_sha256"] == digest(read(lists/(owner.name+".evidence")))
            and result["plugin_hashes"] == SITE and (run.returncode == 0) ==
            (result["exact_streams"] == 34), "wrong HTTP verification owner or status")
    return result, run.returncode


def emit(folder, name, data):
    path = folder/(name+".json")
    with path.open("x", encoding="utf-8", newline="\n") as f:
        print(json.dumps(data, sort_keys=True, allow_nan=False), file=f)
    return path


def verify(parent, site, owner, report, lists, out):
    doc = deployment(parent, site)
    http, status = replay(parent, site, owner, report, lists)
    extra = proof(owner, site, doc)
    emit(out, "proof", extra)
    projected = projection(owner, report)
    projection_path = emit(out, "projection", projected)
    direct = subprocess.check_output([sys.executable, "-B", str(site/"vtc22_audit.py"),
                                      str(owner), str(projection_path)], cwd=site)
    direct_path = out/"vtc.json"
    with direct_path.open("xb") as f:
        f.write(direct)
    layout = parent.parent/"tw22stack64"/"tw22-sv64-layout.json"
    detail = coverage(owner, report, direct_path, layout)
    cov_path = emit(out, "coverage", detail)
    steps = projected["eligible_steps"]
    hashes = detail["projection_worker_sha256"]
    require(extra["verified_steps"] == steps > 0 and detail["projection"] == projected
            and extra["trace_sha256"] == [hashes[f"rank-{i}.jsonl"] for i in range(4)]
            and extra["actual_input_checks"] == extra["boundary_checks"] == 4*189*steps
            and detail["verified_calls"] == detail["direct_calls"] > 0
            and detail["mode"] == "verify" and detail["source_sha256"] == LONG,
            "independent projection or direct-write coverage")
    ranks = resident(owner, detail["pids"])
    emit(out, "resident", ranks)
    return dict(owner=owner.name, manifest_sha256=MANIFEST, live=LIVE, packer=PACKER,
                evidence_sha256=http["manifest_sha256"], report_sha256=projected["report_sha256"],
                coverage_sha256=digest(read(cov_path)), ranks=ranks, exact_roundtrips=4*173,
                # The worker asserts the ordered list before each successful
                # mixed step. It does not emit a per-call ND value trace.
                expected_nd_restores_from_verified_steps=4*173*steps,
                eligible_steps=steps, boundary_checks=extra["boundary_checks"],
                actual_input_checks=extra["actual_input_checks"], direct_calls=detail["direct_calls"],
                verified_calls=detail["verified_calls"], guard_bypass_steps=detail["guard_bypass_steps"],
                numerical_credit_for_fallback=False, http_exit=status,
                measured_exact=http["measured_exact"], exact_streams=http["exact_streams"],
                first_differences=http["first_differences"], free_http_exact=status == 0,
                diagnostic_only=True, full_state_credit=False, numerical_gate_passed=False,
                formal=False, throughput_claim=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "site", "owner", "report"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--lists", type=Path)
    cli.add_argument("--reports", type=Path)
    args = cli.parse_args()
    paths = [args.parent, args.site, args.owner, args.report]
    require(not any(p.is_symlink() for p in paths), "symlink input")
    parent, site, owner, report = [p.resolve(strict=True) for p in paths]
    lists = (args.lists or report.parent).resolve(strict=True)
    if args.reports:
        out = args.reports.resolve()
        require(not args.reports.is_symlink() and all(p not in out.parents for p in
                (owner, site, parent)), "reports must be outside the owner and deployments")
        out.mkdir(mode=0o700)
        result = verify(parent, site, owner, report, lists, out)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            result = verify(parent, site, owner, report, lists, Path(tmp))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    raise SystemExit(result["http_exit"])


if __name__ == "__main__":
    main()
