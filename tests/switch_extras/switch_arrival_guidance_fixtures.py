"""Synthetic arrival profiles after a real, replayable joint-planner prefix."""

from contextlib import contextmanager
import csv
import hashlib
import json
from unittest.mock import patch

import switch_arrival_pipeline_cases as pipeline
import switch_arrival_shift_fixtures as shift


def _setup(test):
    run = pipeline.ArrivalPipeline()
    test.addCleanup(run.doCleanups)
    run.setUp()
    # Keep a private ledger and reference set outside the serialized bundle.
    test._arrival_guidance_run = run
    return run


def _profile(test, root, batch, site, mode):
    control = batch["arm"] == "control"
    batch["arrival_path"] = shift.gates.paths._path(root, batch, "compute")
    template = "split" if control or mode == "communication" else "fused"
    shift.gates._convert(test, root, batch, site, template)
    doc = batch["arrival_path"]
    if not control:
        (file,) = doc["files"]
        path = root / file["path"]
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
        change = shift._launch if mode == "launch" else shift._communication
        change(test, doc, rows)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=reader.fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        file["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return doc


def _capture(test, bundle, request, history, *, mode=None, **options):
    run = getattr(test, "_arrival_guidance_run", None) or _setup(test)
    run.proofs.clear()
    options.setdefault("root", run.f.root)
    active = {}

    @contextmanager
    def activate(arm, cfg, sid):
        active["arm"] = arm
        with run.activate(arm, cfg, sid) as proof:
            yield proof
        if mode:
            batch = dict(proof, requests=active.pop("requests"), arm=arm)
            proof["arrival_path"] = _profile(
                test, options["arrival_profile_root"], batch, bundle["site"], mode
            )

    def capture(*args):
        rows = run.capture(*args)
        if mode:
            active["requests"] = rows
            for rank in run.proofs[-1]["arrival_steps"]["ranks"]:
                rank["steps"][7].update(start_ns=24_250_000, end_ns=25_150_000)
                rank["steps"][8].update(start_ns=25_200_000, end_ns=25_980_000)
        elif len(run.proofs) > 2 and active["arm"] != "control":
            # Use two distinct failed observations, never a service label.
            rows[0][1]["first_ms"] = 2.2 if request["step"] == 0 else 2.9
        return rows

    with patch.object(pipeline.evidence.arrival, "capture", capture):
        return pipeline.evidence.collect(
            bundle["case"],
            bundle["policy"],
            request,
            run.f.ref,
            activate,
            None,
            profile=bundle["profile"],
            history=history,
            **options,
        )


def collect(test, bundle, request, *, history, **kwargs):
    """Run one uninstrumented, freshly activated screen, forwarding planner options."""
    return _capture(test, bundle, request, history, **kwargs)


def build(test, root, *, mode="launch", prefix=1):
    """Use a bounded Cartesian space so graph-only neighbours survive enumeration."""
    test.assertIn(mode, ("launch", "communication"))
    f = _setup(test).f
    f.case["space"].update(
        max_num_seqs=[32, 48], max_num_batched_tokens=[4096, 8064], kv_cache_gib=[16, 12]
    )
    f.space = pipeline.switch_space.enumerate_space(f.case)
    f.policy.update(case_sha256=pipeline.digest(f.case), full_lookahead=True, budget=6)
    test.assertTrue(type(prefix) is int and 0 <= prefix < f.policy["budget"])
    source = shift.gates.switch_patch.FIXTURE
    catalog = json.loads(source.with_name("catalog.json").read_text(encoding="utf-8"))
    site = shift.gates.sites.freeze(shift.gates.sites.LABEL, source)
    job = dict(case=f.case, policy=f.policy, profile=f.profile, site=site, history=[])
    history = job["history"]
    for _ in range(prefix):
        request = f.plan(history)["decision"]["request"]
        history.append(collect(test, job, request, history=history))
    job["request"] = request = f.plan(history)["decision"]["request"]
    job["screen"] = collect(test, job, request, history=history)
    job["instrumented"] = _capture(
        test,
        job,
        request,
        history,
        mode=mode,
        arrival_profile_root=root,
        arrival_site_source=source,
    )
    return job, source, catalog
