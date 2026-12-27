"""S252. Read four closed audits before allowing Q64 timing of exactly one wheel.

A1 is the S206 free reference for both three-way comparisons. S245's own
vs_native field uses a different, historical native service. Keep both.
No model execution, new claims, scheduling, timing results or QA verdicts.
"""
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

import client160
import deploy183 as deploy
import native176 as n
import plan160 as plan
import queue202 as q
import response179
import stage160
from plan160 import score, check, digest, read, save


HERE = Path(__file__).resolve().parent
WHEEL = "fa3580638bbbad3f7f1d4d071dede8bba107485fcb0fabcd60d7852bed1eda93"
REPORT = "6010c1af44e6a98e7e42869cda0d5c3e43b3253bbbd03aa0a824f6883e3c5f6c"
# S251's result hash is issued by its single registered controller after MAIN
# closes. Rebuild that result from the actual service and compare every byte.
SOURCES = {
    251: ("control251.5suL3Mdc", "ctrl251-64",
          "69834ff653081ba026bd811cb68f4c2193e7334a6421065ad76324cd4b1eda88", None),
    245: ("verify245.ltpY525f", "verify245-64-ltpy525f",
          "c41c1a511f59548b9b66b82572a2bae59fca6c4e7d022b5ecd519644d753456a",
          "8f5ad31706a79b640f6e533e432868946829d64b4f35aefe18a23b182176ea6d"),
    244: ("threads244.uM9aTopH", "threads244-64-um9atoph",
          "d7c6568d661ea7a6b544e9c7bd37edf38b8971ac4949aa2f95efd135a7c886a4",
          "349c2cdc540804d846601a4d46d79125c1f10efa8342865e22da598c94cc8b96"),
    248: ("control248.wmEAQUFg", "ctrl248-64",
          "deba3bad04e620467ed2c5cbbfe50a16d4da72faed275e0d619e4b1ebbd8b542",
          "ddd608c78814adb45151d392e661ac40a61c576e88209ee206333778486aab88"),
}


def guard(pin):
    check(HERE == q.HERE == Path.cwd() and HERE.name.startswith("tw202-pairs.m252.")
          and sys.version_info[:2] == (3, 11), "isolated Python 3.11 job")
    q.guard(pin)
    check(deploy.WHEEL == WHEEL, "S242b deployment required")


def sealed(stage):
    suffix, key, launch, expected = SOURCES[stage]
    job = q.E/("tw202-pairs." + suffix)
    claim = q.E/f"tw{stage}-claim.json"
    files = [claim, *(job/f for f in ("identity.json", "launch.sha256", "terminal.json", "result.json"))]
    check(job.resolve(strict=True) == job and all(p.resolve(strict=True) == p for p in files)
          and not (job/"failure.json").exists(), "unfinished or unsafe source")
    ident = read(claim)
    check(ident == read(job/"identity.json") and ident["job"] == job.name
          and ident["launch"] == launch == digest(job/"launch.sha256")
          and ident["pid"] > 0 and ident["ticks"] > 0 and ident["formal"] is False, "controller")
    result = digest(job/"result.json")
    if expected is not None:
        check(result == expected, "source digest")
    row = read(job/"result.json")
    terminal = read(job/"terminal.json")
    if stage == 251:
        check(terminal == dict(formal=False, lossless=False, exact=True, result=result)
              and row["exact"] is True, "S251 has no passing terminal")
    if stage == 248:
        check(terminal == dict(formal=False, lossless=False, three=row["three"], result=result),
              "S248 terminal")
    if stage == 245:
        check(terminal == dict(formal=False, lossless=False, coverage=row["coverage"]), "S245 terminal")
    if stage == 244:
        check(terminal == dict(formal=False, lossless=False, matched=2), "S244 terminal")
    owner = q.owner(key)
    check(owner.name == row["owner"] and not row["formal"] and not row["lossless"], "owner")
    return dict(job=job.name, launch=launch, claim=digest(claim), owner=owner.name,
                manifest=digest(owner/"SHA256SUMS"), terminal=digest(job/"terminal.json"), result=result)


def audit(stage, ref):
    job = q.E/ref["job"]
    sp.run(["sha256sum", "--quiet", "-c", "launch.sha256"], cwd=job, check=True)
    data = sp.check_output([sys.executable, "-B", f"control{stage}.py", "audit", ref["launch"],
                            "64", SOURCES[stage][1]], cwd=job, timeout=600)
    check(data == (job/"result.json").read_bytes() and sealed(stage) == ref, "audit drift")
    return json.loads(data)


def coverage(verify, measure, common):
    check(verify["wheel"] == measure["wheel"] == WHEEL and verify["common"] == common
          and verify["profile"] == 64 and verify["peak"] == 32 and verify["diagnostic_only"]
          and measure["transport"] == "threads" and measure["pool"] == 924
          and verify["pool"] in (892, 924), "free arms")
    v, m = verify["proof"], measure["proof"]
    for proof in (v, m):
        check(len(proof["pids"]) == len(set(proof["pids"])) == 4 and proof["resident"] == 692
              and proof["direct_calls"] > 0 and proof["mixed_events"] > 0, "workers")
    check(v["input_checks"] == v["output_checks"] == 756 * len(v["projection_rows"])
          == 756 * verify["coverage"]["projection_steps"] > 0 and verify["coverage"]["direct_exercised"]
          and m["input_checks"] == m["output_checks"] == 0 and len(m["projection_rows"]) == 1
          and {x["pid"] for x in measure["markers"]} == set(m["pids"]), "numerical coverage")


def qualify_pair(source, witness, rows, refs, a1, historic, common):
    b, c = rows[source], rows[witness]
    pool = b["pool"]
    check(b["launch"] == refs[source]["launch"] and c["plan"]["launch"] == refs[witness]["launch"]
          and c["plan"]["source"] == c["source"] == refs[source]["result"]
          and c["plan"]["report"] == REPORT and c["plan"]["pool"] == c["blocks"] == pool
          and c["plan"]["automatic_pool"] is (pool == 924) and q.q.exact(c["three"], c),
          "native witness")
    root = q.E/b["owner"]/"candidate"
    native = q.E/c["owner"]/"native"
    entry = read(root/"ENTRY_PLAN.json")
    active = entry["common"] if source == 245 else entry["slot"]["common"]
    check(active == common and entry.get("qualification") is None and entry["profiling"] is False,
          "protocol")
    check(n.capacity(root, 64) == pool and n.capacity(native, 64, None if pool == 924 else pool) == pool,
          "witness capacity")
    log = "\n".join((native/("server." + f)).read_text(errors="replace") for f in ("stdout", "stderr"))
    sizes = {int(x) for x in re.findall(r"Overriding num_gpu_blocks=(\d+) with num_gpu_blocks_override=", log)}
    before = pool
    if pool != 924:
        before, = sizes
        check(before >= pool, "native C override increased pool")
    free = n.order174.packets(root, 64, b["client"])
    control = n.order174.packets(native, 64, c["client"])
    three = response179.compare(a1, free, control)
    check(three == c["three"] and n.order174.compare(free, control) == c["comparison"]
          and n.order174.compare(historic, control) == c["vs_base"], "native comparisons")
    current = n.order174.compare(a1, free)
    old = n.order174.compare(historic, free)
    if source == 245:
        check(old["matched"] == b["vs_native"]["measured_exact"], "historical anchor")
    else:
        check(current == b["vs_a"] and current["matched"] == 2, "S206 anchor")
    return dict(source=source, witness=witness, three=three, free_vs_s206_a1=current["matched"],
                free_vs_historical=old["matched"], native_c_vs_historical=c["vs_base"]["matched"],
                candidate_blocks=pool, native_c_blocks=c["blocks"], native_c_before_override=before,
                native_c_automatic=c["plan"]["automatic_pool"],
                native_c_override=None if pool == 924 else pool, client=b["client"], control_client=c["client"])


def evidence(t, pin, rows, refs):
    v, m = rows[245], rows[244]
    bound = stage160.bound(t, q.PLAN)
    common = bound["common"]
    coverage(v, m, common)
    archive = q.E/"tw202-pairs.byqoKWRE/report64.json"
    check(digest(archive) == REPORT, "S206 report")
    a = read(archive)["pairs"][0][0]
    h, _ = score.historical(t, "A")
    owners = [rows[k]["owner"] for k in (245, 251, 244, 248)]
    check(a["arm"] == "A" and a["round"] == 1 and a["protocol"] == common
          and a["owner"] == m["native_owner"] and a["receipt"] == m["native_receipt"]
          and h["owner"] == v["native"] and len(set(owners + [a["owner"], h["owner"]])) == 6,
          "independent services")
    a_root = q.owner("q64-r1-a")/"native"
    h_root = t.d.parent/h["owner"]/"native"
    check(a_root.parent.name == a["owner"] and q.runner.tree(a_root) == a["tree"], "native A1")
    a1 = n.order174.packets(a_root, 64, a["receipt"])
    old = n.order174.packets(h_root, 64, h["client_sha256"])
    numerical = qualify_pair(245, 251, rows, refs, a1, old, common)
    measurement = qualify_pair(244, 248, rows, refs, a1, old, common)
    return dict(verify=numerical["three"], measure=measurement["three"], workers=v["proof"],
                measure_workers=m["proof"], owners=owners, profile=64, common=common, launch=pin,
                free_exact=m["vs_a"]["matched"], receipts=refs, wheel=WHEEL,
                baselines=dict(s206_a1=dict(owner=a["owner"], client=a["receipt"], report=REPORT,
                                            blocks=n.capacity(a_root, 64)),
                               historical=dict(owner=h["owner"], client=h["client_sha256"])),
                comparisons=dict(verify=numerical, measure=measurement), free_lossless=False,
                worker_state_proven=False, timing_only=True, formal_pairs=0, accepted=False)


def context():
    t = score.context(q.D, 64)
    t.unified = True
    check(deploy.wheel(t).resolve(strict=True) == HERE/"q38_weave-0.2.1-py3-none-any.whl"
          and digest(deploy.wheel(t)) == WHEEL and deploy.site(t) == HERE/"site", "deployment")
    deploy.files(t)
    return t


def fresh(pin, path, sha):
    guard(pin)
    t = context()
    actual = client160.qualification(t, q.PLAN, path, sha)
    slots = [s["key"] for s in actual["slots"]]
    check(actual["release"] == WHEEL and slots == [k for k64, k in q.schedule() if k64 == 64],
          "qualified rounds")
    print(json.dumps(slots))


def main(pin):
    guard(pin)
    refs = {s: sealed(s) for s in SOURCES}
    rows = {s: audit(s, ref) for s, ref in refs.items()}
    t = context()
    ev = evidence(t, pin, rows, refs)
    check(refs == {s: sealed(s) for s in SOURCES}, "changed evidence")
    guard(pin)
    record, proof = HERE/"independent64.json", HERE/"proof64.json"
    # Never overwrite existing evidence. The final proof becomes visible only
    # after validation in a separate interpreter using the deployment reader.
    if not record.exists():
        save(record, ev)
    check(record.resolve(strict=True) == record and read(record) == json.loads(json.dumps(ev)),
          "independent evidence conflict")
    wire = t.wire
    obj = dict(schema="qwen38.c32.candidate-qualification/v1", actual_candidate_checks_passed=True,
               scope="native matched long-run timing only", model_id=wire.MODEL, revision=wire.REVISION,
               input_tokens=65536, output_tokens=512, offered_concurrency=32, physical_npu=[2, 3, 4, 5],
               inputs_sha256=digest(plan.input_path(t)), runtime_identity_sha256=digest(q.PLAN/"64/runtime.json"),
               candidate_source=wire.ref3(deploy.wheel(t)), independent_evidence=wire.ref3(record))
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        staged = Path(tmp)/proof.name
        save(staged, obj)
        sha = digest(staged)
        code = ("from qualify252 import fresh, Path, sys; "
                "fresh(sys.argv[1], Path(sys.argv[2]), sys.argv[3])")
        def verify(path):
            return json.loads(sp.check_output([sys.executable, "-B", "-c", code, pin, str(path), sha],
                                              cwd=HERE, timeout=300))
        slots = verify(staged)
        if not proof.exists():
            os.link(staged, proof)
        check(proof.resolve(strict=True) == proof and verify(proof) == slots, "published qualification")
    print(json.dumps(dict(proof=sha, independent=digest(record), slots=slots, wheel=WHEEL,
                          timing_only=True, formal_pairs=0, free_lossless=False), sort_keys=True))


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
