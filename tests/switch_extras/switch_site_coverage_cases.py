"""Replay synthetic four-width runtime calls with missing work and asymmetric TP lanes."""

import csv
import hashlib
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import load_file, save_file

from switch_checkpoint_cases import weights
import switch_rewrite_preflight_cases as fixtures
from switch_rewrite_sites_cases import MODEL, fx, link, probe, runtime_fixture


def _tp_weights(path, **kw):
    """Make both KV heads shardable in the tiny local fixture before inventory checks."""
    weights(path, **kw)
    config = path / "config.json"
    cfg = json.loads(config.read_bytes())
    cfg["num_key_value_heads"] = 2
    config.write_text(json.dumps(cfg), encoding="utf-8")
    file = path / "model.safetensors"
    tensors = load_file(str(file))
    for key in ("k", "v"):
        tensors[f"model.layers.0.self_attn.{key}_proj.weight"] = np.zeros((4, 4), dtype="float32")
    save_file(tensors, str(file))


def _pair_lanes(record):
    # The generic DP fixture emits one copy per physical worker. TP emits once
    # per slot and the finish depends on both lanes' last device tasks.
    spec = record["export"]
    groups = spec["dependencies"]["groups"]
    for group, links in zip(record["arm"]["groups"], groups):
        for req in group["requests"]:
            req["visible_ns"] = sorted(set(req["visible_ns"]))
        for ends in links["finishes"]:
            rank, index = ends[0].split("_")
            ends.insert(0, f"d{int(rank[1:]) - 1}_{index}")
    spec["dependencies"] = link.chain.bind(spec, groups, synthetic=True)


def _two_segments(rows, groups, *, separate_calls):
    # Divide one 900ns device interval, optionally with a second launch in the gap.
    # Renumber only this lane's activation-wide device ordinals.
    i = next(i for i, row in enumerate(rows) if row[0] == "1")
    second = rows[i]
    first = second.copy()
    first[5] = 440
    second[4], second[5] = int(second[4]) + 450, 450
    rows.insert(i, first)
    groups = json.loads(
        re.sub(r'"d1_(\d+)"', lambda m: f'"d1_{int(m[1]) + 1}"', json.dumps(groups))
    )
    head = groups[0]
    call = next(c for c in head["site_calls"] if c["launch_id"] == "h1_0")
    if not separate_calls:
        call["device_ids"].insert(0, "d1_0")
        head["device_deps"]["d1_0"] = ["h1_0"]
        head["device_deps"]["d1_1"].append("d1_0")
        return groups
    launch = next(h for h in head["host"] if h["id"] == "h1_0")
    end = launch["end_ns"]
    head["host"].append(dict(launch, id="h_extra"))
    head["site_calls"].append(dict(call, launch_id="h_extra", device_ids=["d1_0"]))
    head["device_deps"]["d1_0"] = ["h_extra"]
    launch.update(start_ns=end + 445, end_ns=end + 454, deps=["d1_0"])
    call["observed_ns"] = end + 452
    return groups


def _change(root, record, fault):
    spec = record["export"]
    groups = spec["dependencies"]["groups"]
    entry = spec["files"][0]
    path = root / entry["path"]
    with path.open(newline="") as src:
        rows = list(csv.reader(src))
    if fault in ("extra", "segments"):
        groups = _two_segments(rows, groups, separate_calls=fault == "extra")
    else:
        dropped = set()
        for index, row in enumerate(r for r in rows if r[0] == "1"):
            if fault == "replica" or index == 0:
                row[1:3] = ["MatMul", "MatMul"]
                dropped.add(f"d1_{index}")
        for g in groups:
            g["site_calls"] = [c for c in g["site_calls"] if c["device_ids"][0] not in dropped]
    with path.open("w", newline="") as dst:
        csv.writer(dst).writerows(rows)
    entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    spec["dependencies"] = link.chain.bind(spec, groups, synthetic=True)


class Coverage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        with patch.object(fixtures, "weights", _tp_weights):
            base = fx.checked_entries(cls.root, chunks=(512,))[0]["plan"]
        profiles = base["preflight"]["profiles"]
        cls.layouts = {1: fx.traced_fixture(base)}
        for cfg in [
            *profiles["configs"].values(),
            *(profiles[x]["baseline"] for x in ("new", "old")),
        ]:
            cfg.update(tp=2, dp=2, pp=1, max_num_batched_tokens=65536)
        cls.layouts[2] = fx.traced_fixture(base)

    def replay(self, tp, variant=None):
        plan, receipts = self.layouts[tp]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bundle = runtime_fixture(fx.build(root, plan, receipts))
            req = bundle["request"]
            steps = 0
            for record, (cell, repeat, name) in zip(bundle["records"], probe.sequence(req)):
                if tp == 2:
                    _pair_lanes(record)
                if repeat < plan["warmups"] or name != "new_native" or cell["batch"] != 16:
                    continue
                groups = record["arm"]["groups"][: len(cell["indices"]["batches"])]
                steps += sum(len(r["steps"]) for g in groups for r in g["execution"]["ranks"])
                if variant and repeat == plan["warmups"]:
                    _change(root, record, variant)
            data = link.replay(bundle, root, model_path=MODEL)
            review = link.sites.opportunity(data, "new_native")
            prior = fx.diagnosis.planning(fx.make_case(bundle), plan, data)
            self.assertEqual(prior["site_review"], review)
            complete = variant in (None, "segments")
            if not complete:
                self.assertIsNone(review)
            else:
                self.assertIsNotNone(review)
                if variant == "segments":
                    site = review["source"]
                    self.assertEqual(site["task_segments"], site["calls"] + 1)
            by_width = {r["batch"]: r["arms"]["new_native"] for r in data["sections"]["batches"]}
            self.assertEqual(list(by_width), [1, 5, 8, 16])
            self.assertEqual(by_width[1]["runtime_sites"][0]["ranks"], tp)
            self.assertTrue(all(by_width[b]["site_coverage"]["complete"] for b in (1, 5, 8)))
            local = by_width[16]["site_coverage"]
            all_widths = data["primary"]["new_native"]["site_coverage"]
            self.assertEqual(local["active_steps"], steps)
            for item in (local, all_widths):
                self.assertEqual(item["complete"], complete)
                self.assertEqual(item["missing_steps"] > 0, variant in ("replica", "missing"))
                self.assertEqual(item["tp_disagreements"] > 0, tp == 2 and not complete)
            return local

    def test_idle_dp_does_not_count_as_missing(self):
        for tp in (1, 2):
            with self.subTest(tp=tp):
                self.replay(tp)

    def test_missing_active_dp_replica_in_one_measured_repetition(self):
        self.replay(1, "replica")

    def test_single_missing_prefill_on_a_tp_lane(self):
        self.assertEqual(self.replay(2, "missing")["missing_steps"], 1)

    def test_two_complete_calls_on_one_lane_and_one_on_its_peer(self):
        self.replay(2, "extra")

    def test_one_invocation_can_span_two_segments_on_one_lane(self):
        self.replay(2, "segments")


if __name__ == "__main__":
    unittest.main()
