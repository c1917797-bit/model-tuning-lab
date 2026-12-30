"""Synthetic, independently collected arrival profiles with a change of dominant work."""

import csv
import hashlib
import json

import switch_arrival_site_fixtures as gates


def _communication(test, doc, rows):
    # Keep both sorted device indices per step. The former Mul index now
    # terminates an explicitly serial all-reduce after one fused gate.
    test.assertEqual(len(rows), 2 * len(doc["site_calls"]))
    for call, first, second in zip(doc["site_calls"], rows[::2], rows[1::2]):
        gate, collective = call["device_ids"]
        test.assertEqual(doc["device_deps"][collective], [call["launch_id"], gate])
        test.assertEqual((first["OP Type"], second["OP Type"]), ("Silu", "Mul"))
        start = int(first["Start Time(ns)"])
        width = int(first["Duration(ns)"]) + int(second["Duration(ns)"])
        gate_ns = width // 5
        first.update(
            {
                "Kernel Name": "SiluMul",
                "OP Type": "SiluMul",
                "Duration(ns)": gate_ns,
                "Input Shapes": second["Input Shapes"],
                "Input Data Types": second["Input Data Types"],
            }
        )
        second.update(
            {
                "Kernel Name": "HcclAllReduce",
                "OP Type": "HcclAllReduce",
                "Kernel Type": "HCCL",
                "Start Time(ns)": start + gate_ns,
                "Duration(ns)": width - gate_ns,
                "Input Shapes": "",
                "Input Data Types": "",
            }
        )
        call["device_ids"] = [gate]


def _launch(test, doc, rows):
    # Transfer four fifths of each device interval to its own host launch.
    # The clocks of this fixture differ only by a rank-local constant offset.
    launches = {h["id"]: h for h in doc["host"]}
    test.assertEqual(len(rows), len(doc["site_calls"]))
    for call, row in zip(doc["site_calls"], rows):
        test.assertEqual(row["OP Type"], "SiluMul")
        width = int(row["Duration(ns)"])
        shift = width - width // 5
        launches[call["launch_id"]]["end_ns"] += shift
        row["Start Time(ns)"] = int(row["Start Time(ns)"]) + shift
        row["Duration(ns)"] = width - shift


def build(test, root, *, mode="communication"):
    """Keep the original screen and every measured profile endpoint fixed."""
    test.assertIn(mode, ("communication", "launch"))
    source = gates.switch_patch.FIXTURE
    catalog = json.loads(source.with_name("catalog.json").read_text(encoding="utf-8"))
    site = gates.sites.freeze(gates.sites.LABEL, source)

    def decorate(batch):
        control = batch["arm"] == "control"
        template = "split" if control or mode == "communication" else "fused"
        gates._convert(test, root, batch, site, template)
        if control:
            return
        doc = batch["arrival_path"]
        (file,) = doc["files"]
        path = root / file["path"]
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
        if mode == "communication":
            _communication(test, doc, rows)
        else:
            _launch(test, doc, rows)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=reader.fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        file["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    job = gates.paths.build(test, root, kind="compute", site_source=source, decorate=decorate)
    job["site"] = site
    return job, source, catalog
