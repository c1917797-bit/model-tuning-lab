"""Synthetic TP2 × DP2 arrivals. Only one replica executes the last arrival."""

from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import switch_arrival_pipeline_cases as pipeline
import switch_arrival_site_fixtures as gates


def _partition(run, rows, instrument, mode):
    """Keep the original slot numbers, but assign each request to exactly one TP group."""
    proof = run.proofs[-1]
    round_index = (len(run.proofs) - 1) // 2
    owner = round_index % 2 if mode == "rotate" else 1
    workers = proof["arrival_steps"]["ranks"]
    result = []
    for replica in range(2):
        slow = replica == owner
        assigned = [4] if slow else range(4)
        pin = pipeline.steps.inputs(rows, assigned)
        for lane in workers:
            steps = lane["steps"][7:] if slow else lane["steps"][:7]
            if slow and instrument:
                steps[0].update(start_ns=24_250_000, end_ns=25_150_000)
                steps[1].update(start_ns=25_200_000, end_ns=25_980_000)
            result.append(
                dict(lane, rank=len(result), replica=replica, steps=steps, inputs_sha256=pin)
            )
    proof["arrival_steps"]["ranks"] = result


def _profile(test, root, batch, site, mode):
    """Export the two disjoint schedules with one capture ID and one device map."""
    workers = batch["arrival_steps"]["ranks"]
    target = root / ("kernel_details_" + batch["sample_id"] + ".csv")
    docs, devices = [], []
    with (
        tempfile.TemporaryDirectory(dir=root) as tmp,
        target.open("x", encoding="utf-8", newline="") as stream,
    ):
        for replica in range(2):
            ranks = [r for r in workers if r["replica"] == replica]
            part = dict(batch, arrival_steps=dict(batch["arrival_steps"], ranks=ranks))
            doc = part["arrival_path"] = gates.paths._path(Path(tmp), part, "compute", replica)
            gates._convert(test, Path(tmp), part, site, "split")
            docs.append(doc)
            (file,) = doc["files"]
            devices.extend(file["devices"])
            other = mode == "other_shape" and not doc["first"][4]
            if other:
                for call in doc["site_calls"]:
                    call["shape"] = [8, 64]
            with (Path(tmp) / file["path"]).open(encoding="utf-8", newline="") as src:
                rows = csv.DictReader(src)
                writer = csv.DictWriter(stream, fieldnames=rows.fieldnames)
                if replica == 0:
                    writer.writeheader()
                for row in rows:
                    if other:
                        row["Input Shapes"] = row["Input Shapes"].replace("16,64", "8,64")
                    writer.writerow(row)
    combined = dict(
        docs[0],
        files=[
            dict(
                path=target.name,
                devices=devices,
                sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
            )
        ],
        device_deps={**docs[0]["device_deps"], **docs[1]["device_deps"]},
    )
    for key in ("host", "clocks", "site_calls"):
        combined[key] = docs[0][key] + docs[1][key]
    for key in ("first", "finishes"):
        combined[key] = [a + b for a, b in zip(docs[0][key], docs[1][key])]
    return combined


def build(test, root, *, mode="split"):
    """Return two real collector receipts with synthetic transport and device clocks."""
    test.assertIn(mode, ("split", "other_shape", "rotate"))
    run = pipeline.ArrivalPipeline()
    test.addCleanup(run.doCleanups)
    run.setUp()
    f = run.f
    f.case["baseline"].update(tp=2, dp=2)
    f.case["space"].update(tp=[2], dp=[2])
    f.space = pipeline.switch_space.enumerate_space(f.case)
    f.policy.update(case_sha256=pipeline.digest(f.case))
    request = f.plan()["decision"]["request"]
    source = gates.switch_patch.FIXTURE
    catalog = json.loads(source.with_name("catalog.json").read_text(encoding="utf-8"))
    site = gates.sites.freeze(gates.sites.LABEL, source)

    def collect(instrument):
        run.proofs.clear()
        active = {}

        @contextmanager
        def activate(arm, cfg, sid):
            active["arm"] = arm
            with run.activate(arm, cfg, sid) as proof:
                yield proof
            if instrument:
                batch = dict(proof, requests=active.pop("requests"), arm=arm)
                proof["arrival_path"] = _profile(test, root, batch, site, mode)

        def capture(*args):
            rows = run.capture(*args)
            _partition(run, rows, instrument, mode)
            if instrument:
                active["requests"] = rows
            elif len(run.proofs) > 2 and active["arm"] != "control":
                rows[0][1]["first_ms"] = 2.9
            return rows

        with patch.object(pipeline.evidence.arrival, "capture", capture):
            return pipeline.evidence.collect(
                f.case,
                f.policy,
                request,
                f.ref,
                activate,
                None,
                profile=f.profile,
                root=f.root,
                arrival_profile_root=root if instrument else None,
                arrival_site_source=source if instrument else None,
            )

    bundle = dict(
        case=f.case,
        policy=f.policy,
        profile=f.profile,
        request=request,
        screen=collect(False),
        instrumented=collect(True),
        site=site,
    )
    return bundle, source, catalog
