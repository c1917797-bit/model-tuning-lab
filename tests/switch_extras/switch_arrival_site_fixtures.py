"""Synthetic gate calls attached only to a separately collected arrival profile."""

import csv
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import switch_arrival_path_fixtures as paths

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_patch
    import switch_rewrite_sites as sites


def _convert(test, root, batch, site, mode):
    """Keep the original exported clock offsets, capture IDs and occupied windows."""
    doc = batch["arrival_path"]
    ranks = batch["arrival_steps"]["ranks"]
    (file,) = doc["files"]
    path = root / file["path"]
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        header = [*reader.fieldnames, "OP Type", "Input Shapes", "Input Data Types"]
        rows = list(reader)
    test.assertEqual(len(rows), sum(len(r["steps"]) for r in ranks))
    # One row per rank-step from the original multi-device fixture. Split
    # that interval in device time without stretching the step on the host.
    keys = [(r["rank"], i) for r in ranks for i in range(len(r["steps"]))]
    by_step = dict(zip(keys, rows))
    count = len(doc["first"])
    first = [[] for _ in range(count)]
    last = [[] for _ in range(count)]
    host, deps, calls = [], {}, []
    ops = ("SiluMul",) if mode == "fused" else ("Silu", "Mul")
    stride = 3 if mode == "masked" else len(ops)
    with path.open("w", encoding="utf-8", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=header)
        table.writeheader()
        for i, step in enumerate(ranks[0]["steps"]):
            slots = [slot for slot, *_ in step["slots"]]
            parents = list(dict.fromkeys(key for s in slots for key in last[s]))
            outputs = []
            shape = [8, 64] if mode == "mixed" and i == 8 else list(switch_patch.TASK["shape"])
            for rank in ranks:
                r = rank["rank"]
                row = by_step[r, i]
                test.assertEqual(int(row["Device_id"]), r)
                test.assertEqual(row["Capture ID"], batch["sample_id"])
                at = rank["steps"][i]["start_ns"]
                launch = f"h{r}_{i}"
                host.append(
                    dict(
                        id=launch,
                        kind="launch",
                        thread=r,
                        start_ns=at - 1000,
                        end_ns=at,
                        deps=parents.copy(),
                        slots=slots.copy(),
                    )
                )
                begin, width = int(row["Start Time(ns)"]), int(row["Duration(ns)"])
                ids = []
                for k, op in enumerate(ops):
                    key = f"d{r}_{i * stride + (stride - 1 if k else 0)}"
                    deps[key] = [launch, *ids]
                    ids.append(key)
                    offset = k * width // len(ops)
                    arity = 1 if op == "Silu" else 2
                    table.writerow(
                        {
                            **row,
                            "Kernel Name": op,
                            "Kernel Type": "AI_VECTOR_CORE",
                            "Start Time(ns)": begin + offset,
                            "Duration(ns)": (k + 1) * width // len(ops) - offset,
                            "OP Type": op,
                            "Input Shapes": ";".join([",".join(map(str, shape))] * arity),
                            "Input Data Types": ";".join(["FLOAT"] * arity),
                        }
                    )
                if mode == "masked":
                    # The parallel communication task spans *both* compute
                    # segments. In start/end order it follows the shorter SiLU.
                    table.writerow({**row, "Kernel Name": "HcclAllReduce", "Kernel Type": "HCCL"})
                    key = f"d{r}_{i * stride + 1}"
                    deps[key] = [launch]
                    outputs.append(key)
                calls.append(
                    dict(
                        **site,
                        line=16,
                        dtype=switch_patch.TASK["dtype"],
                        shape=shape.copy(),
                        launch_id=launch,
                        observed_ns=at - 500,
                        device_ids=ids,
                    )
                )
                outputs.append(ids[-1])
            for slot, prefill, _, emitted in step["slots"]:
                if prefill and emitted:
                    first[slot] = outputs.copy()
                last[slot] = outputs.copy()
    file["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    doc.update(host=host, device_deps=deps, first=first, finishes=last, site_calls=calls)


def build(test, root, *, mode="split"):
    """Return a paired offline bundle, pinned model path and matching review catalog."""
    test.assertIn(mode, ("split", "fused", "mixed", "masked", "growth", "optimized", "dominant"))
    source = switch_patch.FIXTURE
    catalog = json.loads(source.with_name("catalog.json").read_text(encoding="utf-8"))
    site = sites.freeze(sites.LABEL, source)
    test.assertEqual(site["sha256"], switch_patch.SOURCE)
    test.assertEqual(site["sha256"], catalog["source_sha256"])

    def decorate(batch):
        treatment = batch["arm"] != "control"
        if mode == "growth" and treatment:
            batch["requests"][0][1]["first_ms"] = 2.6
            for rank in batch["arrival_steps"]["ranks"]:
                for step, (start, end) in zip(
                    rank["steps"][7:],
                    [(24_250_000, 25_300_000), (25_320_000, 26_500_000), (26_800_000, 26_900_000)],
                ):
                    step.update(start_ns=start, end_ns=end)
            batch["arrival_path"] = paths._path(root, batch, "compute", "growth")
        kind = "fused" if mode == "optimized" and treatment else mode
        if mode == "dominant":
            # Keep both the post-dispatch window and total gate time fixed.
            for rank in batch["arrival_steps"]["ranks"]:
                rank["steps"][7]["end_ns"] += 400000
                rank["steps"][8]["start_ns"] += 400000
            batch["arrival_path"] = paths._path(root, batch, "compute", "dominant")
            kind = "mixed"
        _convert(test, root, batch, site, kind)

    bundle = paths.build(
        test,
        root,
        kind="compute",
        site_source=source,
        decorate=decorate,
    )
    bundle["site"] = site
    return bundle, source, catalog
