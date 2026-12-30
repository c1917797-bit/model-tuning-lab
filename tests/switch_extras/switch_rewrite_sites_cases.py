"""Private four-width site, allocator and Monkeypatch replay. All device records are synthetic."""

from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import switch_rewrite_chain_cases as host
from switch_rewrite_allocation_cases import make_wait

fx = host.fx
joint, link, probe, digest = fx.joint, fx.link, fx.probe, fx.digest
MODEL = fx.ROOT / "examples/switch_graph/modeling.py"
GIB = 2**30


def runtime_fixture(bundle):
    """Make an explicit synthetic host launch for each known artificial CSV segment."""
    req = bundle["request"]
    site = link.sites.freeze("silu_mul", MODEL)
    bundle["request"] = probe.request(
        req["plan"],
        req["price"],
        limit_ns=req["limit_ns"],
        overhead_ns=req["overhead_ns"],
        host_events=True,
        site=site,
    )
    for rec, (_, repeat, name) in zip(bundle["records"], probe.sequence(req)):
        compute = (name == "new_native") ^ (repeat < req["plan"]["warmups"])
        groups = []
        indices = Counter()
        for i, g in enumerate(rec["arm"]["groups"]):
            calls = []
            launch = []
            deps = {}
            ends = [[] for _ in g["requests"]]
            for rank in g["execution"]["ranks"]:
                r = rank["rank"]
                prior = []
                for step in rank["steps"]:
                    key = f"d{r}_{indices[r]}"
                    h = f"h{r}_{indices[r]}"
                    indices[r] += 1
                    end = step["start_ns"]
                    launch.append(
                        dict(
                            id=h, kind="launch", start_ns=end - 8, end_ns=end, thread=r, deps=prior
                        )
                    )
                    if compute:
                        calls.append(
                            dict(
                                **site,
                                line=16,
                                shape=[16, 64],
                                dtype="float32",
                                observed_ns=end - 2,
                                launch_id=h,
                                device_ids=[key],
                            )
                        )
                    deps[key] = [h]
                    prior = [key]
                    for slot, _, _, _ in step["slots"]:
                        ends[slot] = [key]
            groups.append(
                dict(group_index=i, host=launch, device_deps=deps, finishes=ends, site_calls=calls)
            )
        spec = rec["export"]
        spec["dependencies"] = link.chain.bind(spec, groups, synthetic=True)
    return bundle


def allocation_fixture(bundle):
    req = bundle["request"]
    cap = int(req["plan"]["preflight"]["profiles"]["new"]["hardware"]["hbm_gib"] * GIB)
    bundle["request"] = probe.request(
        req["plan"],
        req["price"],
        limit_ns=req["limit_ns"],
        overhead_ns=req["overhead_ns"],
        host_events=True,
        allocations=True,
    )
    for rec in bundle["records"]:
        rec["arm"]["peak_bytes"][0] = cap - GIB
        for i, g in enumerate(rec["export"]["dependencies"]["groups"]):
            wait, launch = g["host"]
            wait["kind"] = "sync"
            wait["end_ns"] = launch["end_ns"] - 100
            launch["start_ns"] = wait["end_ns"]
            g["allocation_waits"] = []
            if rec["arm"]["name"] == "new_native":
                consumer = next(iter(g["device_deps"]))
                g["allocation_waits"].append(
                    make_wait(
                        wait,
                        consumer,
                        sequence=i * 3,
                        live=cap - GIB,
                        requested=2 * GIB,
                        released=2 * GIB,
                    )
                )
    return bundle


class DirectEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.calls = cls.root / "calls"
        cls.alloc = cls.root / "capacity"
        cls.calls.mkdir()
        cls.alloc.mkdir()
        plan, recv = fx.traced_fixture(fx.checked_entries(cls.root)[0]["plan"])
        cls.bundle = runtime_fixture(fx.build(cls.calls, plan, recv))
        cls.memory = allocation_fixture(
            host.correlate(fx.build(cls.alloc, plan, recv, lead_ns=host.LEAD))
        )
        for folder, b in ((cls.calls, cls.bundle), (cls.alloc, cls.memory)):
            (folder / probe.MANIFEST).write_text(json.dumps(b), encoding="utf-8")
        cls.data = link.replay(cls.bundle, cls.calls, model_path=MODEL)

    def test_explicit_worker_line_signature_and_positive_critical_share(self):
        data = self.data
        self.assertTrue(data["synthetic"] and data["site_log_checked"])
        self.assertFalse(data["performance_evidence"] or data["deployment_permitted"])
        native = data["primary"]["new_native"]
        row = native["runtime_sites"][0]
        self.assertEqual((row["line"], row["shape"], row["dtype"]), (16, [16, 64], "float32"))
        self.assertEqual(row["ranks"], 4)
        self.assertEqual(row["calls"], row["task_segments"])
        self.assertEqual(row["calls"], sum(row["phases"].values()))
        self.assertGreater(row["critical_fraction"], 0.5)
        self.assertGreater(row["removable_lower_ns"], 0)
        self.assertEqual(data["primary"]["new_optimized"]["runtime_sites"], [])
        text = json.dumps(data)
        for key in ("launch_id", "device_ids", "observed_ns", "activation_sha256"):
            self.assertNotIn(json.dumps(key) + ":", text)
        self.assertNotIn(json.dumps(str(MODEL)), text)
        for part in ("batches", "coverage"):
            self.assertEqual([x["batch"] for x in data["sections"][part]], [1, 5, 8, 16])
            self.assertTrue(
                all(x["arms"]["new_native"]["runtime_sites"] for x in data["sections"][part])
            )
        for fault in ("overrun", "parallel", "shape", "tail_shape", "tail_missing"):
            altered = deepcopy(data)
            local = altered["sections"]["batches"][0]["arms"]["new_native"]["runtime_sites"][0]
            tail = altered["sections"]["coverage"][-1]["arms"]["new_native"]
            if fault == "overrun":
                altered["overrun_ns"] = 1
            if fault == "parallel":
                local["removable_lower_ns"] = 0
            if fault == "shape":
                local["shape"] = [99, 64]
            if fault == "tail_shape":
                tail["runtime_sites"][0]["shape"] = [99, 64]
            if fault == "tail_missing":
                tail["site_coverage"]["complete"] = False
            self.assertIsNone(link.sites.opportunity(altered, "new_native"))

    def test_cli_rechecks_source_before_offline_generation_and_cpu_rollback(self):
        case = fx.make_case(self.bundle)
        req = self.bundle["request"]
        files = []
        for key in ("plan", "price"):
            path = self.root / (key + ".json")
            path.write_text(json.dumps(req[key]), encoding="utf-8")
            files.append(str(path))
        case_path = self.root / "case.json"
        case_path.write_text(json.dumps(case), encoding="utf-8")
        out = self.root / "review"
        pack = self.root / "probe.json"
        args = [
            "plan",
            str(case_path),
            str(self.calls),
            "--model",
            str(MODEL),
            "--catalog",
            str(MODEL.with_name("catalog.json")),
        ]
        with redirect_stdout(StringIO()):
            joint.main(
                [
                    "rewrite",
                    "profile-plan",
                    *files,
                    "--limit-ns",
                    str(req["limit_ns"]),
                    "--overhead-ns",
                    str(req["overhead_ns"]),
                    "--model",
                    str(MODEL),
                    "--runtime-site",
                    "silu_mul",
                    "--host-events",
                    "--out",
                    str(pack),
                ]
            )
            self.assertEqual(digest(joint.load(pack)), digest(req))
            joint.main(args + ["--out", str(out)])
        report = joint.load(out / "report.json")
        self.assertTrue(report["opportunity"]["known"])
        self.assertTrue(report["opportunity"]["synthetic"])
        op = report["operator"]
        self.assertEqual(op["action"], "cpu_patch_checked")
        self.assertTrue(op["oracle"]["intentional_corruption_rejected"])
        self.assertTrue(op["patch"]["activated"] and op["patch"]["rollback"])
        self.assertFalse(op["patch"]["npu_candidate"] or op["patch"]["deployment_permitted"])
        self.assertNotIn("operator_sha256", joint.load(out / "policy.json"))
        self.assertFalse(report["fixed_batch_benchmark"]["timing_measured"])
        self.assertEqual(
            set(joint.load(out / "processes.json")), {"enabled", "disabled", "uninstalled"}
        )

    def test_site_error_cannot_be_ignored_or_relabelled(self):
        with self.assertRaisesRegex(ValueError, "pinned model"):
            link.replay(self.bundle, self.calls)
        with self.assertRaisesRegex(ValueError, "source changed"):
            link.replay(self.bundle, self.calls, model_path=Path(__file__))
        for fault in (
            "missing",
            "late",
            "line",
            "signature",
            "rank",
            "duplicate",
            "hash",
            "launch",
            "markers",
        ):
            b = deepcopy(self.bundle)
            g = b["records"][1]["export"]["dependencies"]["groups"][0]
            calls = g["site_calls"]
            call = calls[0]
            if fault == "missing":
                calls.pop()
            if fault == "late":
                call["observed_ns"] = g["host"][0]["end_ns"]
            if fault == "line":
                call["line"] -= 1
            if fault == "signature":
                call["shape"] = [16, 8]
            if fault == "rank":
                call["device_ids"] = ["d1_0"]
            if fault == "duplicate":
                calls.append(call.copy())
            if fault == "hash":
                call["sha256"] = digest("different")
            if fault == "launch":
                call["launch_id"] = "h0_1"
            if fault == "markers":
                g.pop("site_calls")
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                link.replay(b, self.calls, model_path=MODEL)

    def test_explicit_silu_and_mul_dependencies_count_as_one_call(self):
        b = deepcopy(self.bundle)
        # Replace a whole native measurement with separate unary and binary CSV events.
        rec = b["records"][3]
        self.assertEqual(rec["arm"]["name"], "new_native")
        spec = rec["export"]
        entry = spec["files"][0]
        old = self.calls / entry["path"]
        path = self.calls / "kernel_details_split.csv"
        with old.open(newline="") as src, path.open("w", newline="") as dst:
            data = csv.reader(src)
            writer = csv.writer(dst)
            writer.writerow(next(data))
            for row in data:
                self.assertEqual(row[2], "SiluMul")
                writer.writerow(
                    [row[0], "Silu", "Silu", row[3], row[4], 450, "16,64", "FLOAT", "true"]
                )
                writer.writerow(
                    [row[0], "Mul", "Mul", row[3], int(row[4]) + 450, 450, row[6], row[7], "true"]
                )
        entry.update(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        groups = spec["dependencies"]["groups"]

        def part(key, offset=1):
            rank, i = key.split("_")
            return f"{rank}_{2 * int(i) + offset}"

        for g in groups:
            deps = {}
            for call in g["site_calls"]:
                old = call["device_ids"][0]
                first, second = part(old, 0), part(old)
                call["device_ids"] = [first, second]
                deps[first] = [call["launch_id"]]
                deps[second] = [call["launch_id"], first]
            for h in g["host"]:
                h["deps"] = [part(k) for k in h["deps"]]
            g["device_deps"] = deps
            g["finishes"] = [[part(k) for k in end] for end in g["finishes"]]
        spec["dependencies"] = link.chain.bind(spec, groups, synthetic=True)
        data = link.replay(b, self.calls, model_path=MODEL)
        new = data["primary"]["new_native"]["runtime_sites"][0]
        original = self.data["primary"]["new_native"]["runtime_sites"][0]
        self.assertGreater(new["executions"]["split"], 0)
        self.assertEqual(new["calls"], original["calls"])
        self.assertEqual(new["critical_fraction"], original["critical_fraction"])
        self.assertEqual(new["task_segments"], new["calls"] + new["executions"]["split"])
        # Adjacent timestamps and matching shapes alone cannot certify data flow.
        groups[0]["device_deps"]["d0_1"].pop()
        # Leave the first event connected to a valid finish, but not to this Mul.
        groups[0]["finishes"][0].append("d0_0")
        with self.assertRaisesRegex(ValueError, "data dependency"):
            link.replay(b, self.calls, model_path=MODEL)

    def test_capacity_changes_only_covered_waits_and_requires_enough_headroom(self):
        data = link.replay(self.memory, self.alloc)
        self.assertTrue(data["allocation_log_checked"])
        for arm, kind in (("new_native", "capacity"), ("new_optimized", "sync")):
            row = data["primary"][arm]
            self.assertEqual(row["dominant"], kind)
            self.assertEqual(row["allocation"]["count"], 36 if arm == "new_native" else 0)
        case = fx.make_case(self.memory)
        profile = link.profile(case, self.alloc)
        self.assertEqual(profile["allocation"]["max_shortfall_bytes"], GIB)
        self.assertEqual(profile["features"]["memory"], 0)

        def pick():
            return joint.rank.plan(
                case,
                joint.switch_space.enumerate_space(case),
                profile,
                joint.defaults(case, profile),
            )["decision"]

        first = pick()
        self.assertEqual(first["action"], "screen")
        self.assertEqual(first["request"]["treatment"]["kv_cache_gib"], 8)
        row = first["ranking"][0]["capacity_hypothesis"]
        self.assertTrue(row["covers_observed_deficit"])
        self.assertFalse(row["proven"])
        case["space"]["kv_cache_gib"] = [16]
        second = pick()
        self.assertEqual(second["action"], "profile_review")
        self.assertNotIn("request", second)

    def test_changing_rank_peak_or_reusing_transactions_does_not_pass(self):
        for fault in ("peak", "sequence", "release", "retry", "unbound"):
            b = deepcopy(self.memory)
            rec = b["records"][0]
            g = rec["export"]["dependencies"]["groups"][1]
            w = g["allocation_waits"][0]
            if fault == "peak":
                rec["arm"]["peak_bytes"][0] = 1
            if fault == "sequence":
                w.update(sequence=0, release_sequence=1, retry_sequence=2)
            if fault == "release":
                w["released_bytes"] += 1
            if fault == "retry":
                w["success"] = False
            if fault == "unbound":
                g.pop("allocation_waits")
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                link.replay(b, self.alloc)
