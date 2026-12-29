"""Cross-check scheduler, device, host and selection using synthetic clocks on the pinned rows."""

from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import switch_rewrite_msprof_cases as fx

chain = fx.link.chain
probe = fx.probe
link = fx.link
joint = fx.joint
digest = fx.digest
LEAD = 20000


def correlate(bundle):
    """Use one launch per group with an explicit sequence on each active replica."""
    req = bundle["request"]
    bundle["request"] = probe.request(
        req["plan"],
        req["price"],
        limit_ns=req["limit_ns"],
        overhead_ns=req["overhead_ns"],
        host_events=True,
    )
    for rec in bundle["records"]:
        arm = rec["arm"]
        spec = rec["export"]
        counters = Counter()
        records = []
        for j, g in enumerate(arm["groups"]):
            t = g["start_ns"]
            # The first graph has mostly launch work, the second has mostly scheduling.
            split = 100 if arm["name"] == "new_native" else LEAD - 100
            host = [
                dict(id="h0", thread=0, start_ns=t, end_ns=t + split, kind="schedule", deps=[]),
                dict(
                    id="h1",
                    thread=0,
                    start_ns=t + split,
                    end_ns=t + LEAD,
                    kind="launch",
                    deps=["h0"],
                ),
            ]
            ends = [[] for _ in g["requests"]]
            deps = {}
            for rank in g["execution"]["ranks"]:
                r = rank["rank"]
                prev = "h1"
                for step in rank["steps"]:
                    key = f"d{r}_{counters[r]}"
                    counters[r] += 1
                    deps[key] = [prev]
                    prev = key
                    for slot, _, _, _ in step["slots"]:
                        ends[slot] = [key]  # 4 DP-only workers in this fixture
            records.append(dict(group_index=j, host=host, device_deps=deps, finishes=ends))
        spec["dependencies"] = chain.bind(spec, records, synthetic=True)
    return bundle


class Correlated(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.home = cls.root / "probe"
        cls.home.mkdir()
        plan, receipts = fx.traced_fixture(fx.checked_entries(cls.root)[0]["plan"])
        cls.raw = fx.build(cls.home, plan, receipts, lead_ns=LEAD)
        cls.bundle = correlate(deepcopy(cls.raw))
        (cls.home / probe.MANIFEST).write_text(json.dumps(cls.bundle), encoding="utf-8")
        cls.case = fx.make_case(cls.bundle)
        cls.case["space"]["graph"] = [0, 1]
        cls.data = link.replay(cls.bundle, cls.home)

    def test_device_blank_needs_observed_dependencies_across_all_widths(self):
        before = link.replay(self.raw, self.home)
        self.assertFalse(before["host_events_checked"])
        self.assertEqual(before["primary"]["new_native"]["dominant"], "unknown")
        self.assertNotIn("chain", before["primary"]["new_native"])
        data = self.data
        self.assertTrue(data["host_events_checked"])
        self.assertFalse(data["performance_evidence"] or data["quality_evidence"])
        self.assertTrue(data["synthetic"])
        for section in ("batches", "coverage"):
            self.assertEqual([x["batch"] for x in data["sections"][section]], [1, 5, 8, 16])
            for w in data["sections"][section]:
                native = w["arms"]["new_native"]
                c = native["chain"]
                self.assertEqual(c["span_ns"], native["exposure"]["wall_ns"])
                self.assertEqual(c["critical_ns"] + c["unattributed_ns"], c["span_ns"])
                self.assertEqual(c["counts"]["launch"], 3 * len(w["groups"]))
                self.assertEqual(c["by_kind"]["launch"]["lower_ns"], (LEAD - 100) * c["groups"])
                self.assertEqual(c["by_kind"]["compile"]["max_ns"], 0)
                self.assertEqual(
                    c["by_label"]["silu_mul"]["min_ns"], c["by_kind"]["compute"]["min_ns"]
                )
                change = w["change"]
                self.assertEqual((change["before"], change["after"]), ("launch", "schedule"))
                self.assertTrue(change["shift"])
                self.assertFalse(change["automatic_patch"] or change["speedup_proven"])
                delta = change["chain_delta"]
                self.assertEqual(delta["by_kind"]["launch"]["direction"], "decreased")
                self.assertEqual(delta["by_kind"]["schedule"]["direction"], "increased")
                self.assertEqual(
                    sum(change["wall_delta_ns"].values()),
                    delta["critical_delta_ns"] + delta["slack_delta_ns"],
                )
        text = json.dumps(data)
        for key in ("activation_sha256", "device_deps", "sample_sha256", "request_sha256"):
            self.assertNotIn(key, text)

    def test_critical_label_still_requires_runtime_callsite_evidence(self):
        mapping = json.loads((fx.ROOT / "examples/switch_attribution/compute.json").read_bytes())[
            "sources"
        ]
        model = fx.ROOT / mapping[0]["path"]
        mapping[0]["path"] = "@model"
        row = fx.diagnosis.sources(mapping, self.data["primary"]["new_native"], model)[0]
        self.assertGreater(row["device_label_fraction"][0], 0)
        self.assertFalse(row["runtime_call_proven"])
        self.assertIsNone(row["critical_fraction"])

    def test_reject_rebinding_omissions_and_impossible_edges_even_during_warmup(self):
        for fault in (
            "synthetic",
            "clock",
            "file",
            "identity",
            "group",
            "remove",
            "edge",
            "finish",
            "mode",
        ):
            with self.subTest(fault=fault):
                b = deepcopy(self.bundle)
                export = b["records"][0]["export"]
                doc = export["dependencies"]
                r = doc["groups"][0]
                if fault == "synthetic":
                    doc["synthetic"] = False
                if fault == "clock":
                    doc["clocks_sha256"] = digest("different")
                if fault == "file":
                    doc["files_sha256"] = digest("different")
                if fault == "identity":
                    doc["sample_sha256"] = digest("different")
                if fault == "group":
                    r["group_index"] = 1
                if fault == "remove":
                    r["device_deps"].pop("d0_0")
                if fault == "edge":
                    r["host"][0]["deps"] = ["d0_0"]
                if fault == "finish":
                    r["finishes"][0] = ["h1"]
                if fault == "mode":
                    b["request"] = self.raw["request"]
                with self.assertRaises(ValueError):
                    link.replay(b, self.home)

    def test_planner_replays_dependencies_and_leaves_formal_timings_unmeasured(self):
        path = self.root / "case.json"
        path.write_text(json.dumps(self.case), encoding="utf-8")
        out = self.root / "review"
        args = ["plan", str(path), str(self.home)]
        req = self.bundle["request"]
        files = []
        for key in ("plan", "price"):
            file = self.root / (key + ".json")
            file.write_text(json.dumps(req[key]), encoding="utf-8")
            files.append(str(file))
        probe_path = self.root / "request.json"
        with redirect_stdout(StringIO()):
            joint.main(
                [
                    "rewrite",
                    "profile-plan",
                    *files,
                    "--host-events",
                    "--limit-ns",
                    str(req["limit_ns"]),
                    "--overhead-ns",
                    str(req["overhead_ns"]),
                    "--out",
                    str(probe_path),
                ]
            )
            self.assertEqual(digest(joint.load(probe_path)), digest(req))
            joint.main(args + ["--out", str(out)])
            joint.main(args + ["--replay", str(out)])
        data = joint.load(out / "report.json")
        self.assertEqual(data["dominant"], "launch")
        self.assertEqual(data["action"], "screen")
        self.assertEqual(data["next_request"]["treatment"]["graph"], 1)
        self.assertFalse(data["fixed_batch_benchmark"]["timing_measured"])
        self.assertFalse(data["deployment_permitted"])
        self.assertEqual(data["operator"]["action"], "configuration_or_diagnosis")
        profile = joint.load(out / "profile.json")
        self.assertEqual(profile["features"]["gap"], 0)
        self.assertGreater(profile["chain_context"]["launch"], 0.5)
        cfg = self.case["baseline"]
        left = joint.rank.encode(self.case, cfg, profile)
        right = joint.rank.encode(self.case, dict(cfg, graph=1), profile)
        self.assertNotEqual(left[-48:], right[-48:])

    def test_compile_and_queue_do_not_inherit_the_graph_launch_hypothesis(self):
        for kind in ("compile", "queue", "sync"):
            b = deepcopy(self.bundle)
            for rec in b["records"]:
                if rec["arm"]["name"] == "new_native":
                    for record in rec["export"]["dependencies"]["groups"]:
                        start, end = record["host"]
                        start["kind"] = kind
                        start["end_ns"] = end["end_ns"] - 100
                        end["start_ns"] = start["end_ns"]
            case = dict(self.case, rewrite_profile_sha256=digest(b))
            data = link.replay(b, self.home)
            profile = fx.diagnosis.planning(case, b["request"]["plan"], data)
            self.assertEqual(profile["dominant"], kind)
            step = joint.rank.plan(
                case,
                joint.switch_space.enumerate_space(case),
                profile,
                joint.defaults(case, profile),
            )["decision"]
            self.assertEqual(step["action"], "profile_review")
            self.assertEqual(step["review_axes"], fx.diagnosis.AXES[kind])
            self.assertNotIn("request", step)

    def test_available_capacity_does_not_make_graph_a_dma_treatment(self):
        case = self.case
        control = case["baseline"]
        profile = link.profile(case, self.home)
        profile.update(
            dominant="memory", features=dict(compute=0, communication=0, memory=1, gap=0)
        )
        est = joint.switch_space.enumerate_space(case)["baseline_estimate"]
        self.assertGreater(est["headroom_gib"], 0)
        graph = joint.rank.priority(case, dict(control, graph=1), profile, est)
        self.assertEqual(graph["hints"]["memory_pressure"], 0)
        smaller = joint.rank.priority(case, dict(control, prefill_chunk=2048), profile, est)
        self.assertGreater(smaller["hints"]["memory_pressure"], 0)
