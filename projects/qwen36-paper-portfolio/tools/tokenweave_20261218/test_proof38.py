"""Synthetic CPU coverage of the pinned five-file S38 plugin and its receipts."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import proof38 as p
import test_guard23_coverage as fixtures
import test_long26 as prior
from vtc22_coverage import rows


def receipt(rank):
    m = p.loader()
    data = m._summary("", m.SHAPES)
    active, protected = m._scope("")
    proof = [[i, k, n, 2*m.SHAPES[k][0]*m.SHAPES[k][1], True, True, True]
             for i, k, n in active]
    data.update(registered_tensors=304, untouched_registered_tensors=131,
                exact_roundtrips=173, source_storages_released=173,
                restored_storages_released=173, checked_aliases=True,
                proof=proof, proof_sha256=m._digest(proof),
                proof_columns=["edge","role","name","bytes","exact","source_expired","back_expired"],
                protected_formats=[[name, 2] for _, _, name in protected],
                index_sha256=m.INDEX, versions=["0.30.0", "0.30.0"], tp=4,
                rank=rank, physical=rank+2, pid=87+rank, mode="verify", source=p.LIVE, packer=p.PACKER,
                memory=dict(allocated_before=100, allocated_after=100, peak_before=110,
                            peak_after=120, sampled_peak=120, allocated_delta=0))
    return data


def write_ranks(owner):
    d = owner/"candidate"/"q38_resident38"
    d.mkdir(parents=True)
    for i in range(4):
        p.emit(d, f"rank-{i}", receipt(i))
    return d


class Receipts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.owner = Path(tmp.name)
        self.folder = write_ranks(self.owner)
        self.pids = list(range(87, 91))

    def test_require_four_workers_and_exact_files(self):
        self.assertEqual(len(p.resident(self.owner, self.pids)), 4)
        for group in ([87,88,89], [87,88,89,89], [87,89,88,90]):
            with self.assertRaises(ValueError):
                p.resident(self.owner, group)
        (self.folder/"rank-4.json").touch()
        with self.assertRaisesRegex(ValueError, "inventory"):
            p.resident(self.owner, self.pids)

    def test_free_observer_binds_rank_pids_and_mode(self):
        root = self.owner/"Bobs/q38_resident38"
        root.mkdir(parents=True)
        for i in range(4):
            p.emit(root, f"rank-{i}", dict(receipt(i), mode="measure"))
        args = dict(role="Bobs", mode="measure")
        observed = p.resident(self.owner, self.pids, **args)
        self.assertEqual([x["pid"] for x in observed], self.pids)
        self.assertEqual(sum(x["exact_roundtrips"] for x in observed), 692)
        self.assertEqual(p.resident(self.owner, self.pids, role="candidate", mode="verify"),
                         p.resident(self.owner, self.pids))
        with self.assertRaisesRegex(ValueError, "identity"):
            p.resident(self.owner, self.pids[::-1], **args)
        (root/"rank-3.json").write_text(json.dumps(receipt(3)))
        with self.assertRaisesRegex(ValueError, "identity"):
            p.resident(self.owner, self.pids, **args)
        for role, mode in (("Bobs","verify"), ("candidate","measure"),
                           ("Aobs","measure"), ("../candidate","verify"), ("Bobs","test")):
            with self.subTest(role=role, mode=mode), self.assertRaisesRegex(ValueError, "role or mode"):
                p.resident(self.owner, self.pids, role=role, mode=mode)
        with self.assertRaises(TypeError):
            p.resident(self.owner, self.pids, "Bobs", "measure")

    def test_reject_incomplete_or_cross_variant_receipts(self):
        path = self.folder/"rank-2.json"
        for changes in (dict(pid=93), dict(pid=89.0), dict(physical=2), dict(rank=1),
                        dict(source=p.o.LIVE), dict(packer="other"), dict(mode="measure"),
                        dict(exact_roundtrips=172), dict(source_storages_released=172),
                        dict(restored_storages_released=172), dict(weights=172),
                        dict(checked_aliases=False), dict(index_sha256="changed")):
            path.write_text(json.dumps(dict(receipt(2), **changes)))
            with self.subTest(changes=changes), self.assertRaises((ValueError, RuntimeError)):
                p.resident(self.owner, self.pids)
        corrupt = receipt(2)
        corrupt["proof"][80][-1] = False
        corrupt["proof_sha256"] = p.loader()._digest(corrupt["proof"])
        path.write_text(json.dumps(corrupt))
        with self.assertRaisesRegex(RuntimeError, "conversion proof"):
            p.resident(self.owner, self.pids)

    def test_cli_preserves_http_failure(self):
        report = self.owner/"report.json"
        report.touch()
        argv = ["proof38.py", str(self.owner), str(self.owner), str(self.owner), str(report)]
        with patch.object(sys, "argv", argv), patch.object(p, "verify", return_value={"http_exit":2}), \
                patch("builtins.print") as saved, self.assertRaises(SystemExit) as exc:
            p.main()
        self.assertEqual(exc.exception.code, 2)
        self.assertEqual(json.loads(saved.call_args.args[0]), {"http_exit":2})
        for d in (self.owner/"new", self.owner):
            with patch.object(sys, "argv", argv+["--reports",str(d)]), \
                    self.assertRaises((ValueError, FileExistsError)):
                p.main()
        self.assertFalse((self.owner/"new").exists())


class Verification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = prior.Deployment()
        old.setUp()
        cls.addClassCleanup(old.doCleanups)
        cls.parent = old.target
        cls.site = old.case.root/"s38"
        p.o.deploy(cls.parent, cls.site, True)
        fixtures.Coverage.setUpClass()
        cls.addClassCleanup(fixtures.Coverage.doClassCleanups)

    def setUp(self):
        fx = fixtures.Coverage()
        fx.setUp()
        self.addCleanup(fx.doCleanups)
        self.fx = fx
        for name in p.SITE:
            fx.files[name] = p.read(self.site/name)
        ctx = SimpleNamespace(**dict(vars(p.c.review), SITE=p.SITE))
        self.service = p.bind(type(fx).service, review=ctx)
        self.owner = self.service(fx, "verified38", None, 7168)
        write_ranks(self.owner)
        self.report = self.owner/"report.json"

    def test_s38_staged_and_rejected_parent(self):
        doc = p.deployment(self.parent, self.site)
        proof = p.proof(self.owner, self.site, doc)
        self.assertEqual(proof["manifest_sha256"], p.MANIFEST)
        self.assertEqual(len(proof["trace_sha256"]), 4)
        with self.assertRaises(ValueError):
            p.c.projection(self.owner, self.report)
        with self.assertRaises(ValueError):
            p.proof(self.service(self.fx, "measure38", self.owner, 7168), self.site, doc)
        (self.owner/"candidate/site/tw_live.py").write_bytes(p.read(self.parent/"tw_live.py"))
        with self.assertRaises(ValueError):
            p.proof(self.owner, self.site, doc)

    def test_full_coverage_does_not_override_http_or_fallback(self):
        out = self.fx.root/"reports"
        out.mkdir()
        # Real C/S builds, four-rank log readers, standalone VTC CLI and shape
        # validation. Only the absent wire data and historical fixture path
        # use stand-ins here. The synthetic result deliberately mismatches.
        http = json.loads(p.read(self.report))
        check = p.coverage
        with patch.object(p, "replay", return_value=(http, 2)), \
                patch.object(p, "coverage", side_effect=lambda *v:check(*v[:3], self.fx.layout)):
            result = p.verify(self.parent, self.site, self.owner, self.report, out, out)
        self.assertEqual(result["measured_exact"], 6)
        self.assertEqual(result["http_exit"], 2)
        self.assertEqual(result["exact_roundtrips"], 692)
        self.assertEqual(result["verified_calls"], 192)
        self.assertEqual(result["actual_input_checks"], result["eligible_steps"]*4*189)
        self.assertEqual(result["guard_bypass_steps"], [3,4])
        self.assertFalse(any(result[k] for k in ("free_http_exact","numerical_credit_for_fallback",
                                               "full_state_credit","numerical_gate_passed",
                                               "formal","throughput_claim")))
        self.assertEqual({f.stem for f in out.iterdir()},
                         {"proof", "projection", "resident", "coverage", "vtc"})

    def test_reject_boundary_mismatch(self):
        path = self.owner/"candidate/q38_weave/rank-0.jsonl"
        events = rows(p.read(path))
        events[-1]["input_failed"] = [5]
        path.write_text("".join(json.dumps(e)+"\n" for e in events))
        with self.assertRaisesRegex(ValueError, "ALT input"):
            p.projection(self.owner, self.report)

    def test_replay_bound_to_owner_and_listing(self):
        base = self.fx.root
        (base/"tw22paper").mkdir()
        wrapper = base/"tw22paper/stack64_budget22.py"
        wrapper.write_bytes(p.read(Path(p.__file__).with_name("stack64_budget22.py")))
        listing = base/(self.owner.name+".evidence")
        listing.write_bytes(b"synthetic")
        doc = json.loads(p.read(self.report))
        doc.update(manifest_sha256=p.digest(p.read(listing)),
                   verify_budget={"source":{"manifest_sha256":p.MANIFEST}})
        self.report.write_text(json.dumps(doc))
        run = subprocess.CompletedProcess([], 2, stdout=p.read(self.report))
        args = (base/"parent", self.site, self.owner, self.report, base)
        with patch.object(subprocess, "run", return_value=run) as audit:
            self.assertEqual(p.replay(*args), (doc, 2))
            self.assertIn("audit", audit.call_args.args[0])
            self.assertNotIn("run", audit.call_args.args[0])
            run.returncode = 0
            with self.assertRaises(ValueError):
                p.replay(*args)
            run.returncode = 2
            listing.write_bytes(b"stale")
            with self.assertRaises(ValueError):
                p.replay(*args)
            run.stdout += b"\n"
            with self.assertRaises(ValueError):
                p.replay(*args)


if __name__ == "__main__":
    unittest.main()
