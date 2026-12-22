"""CPU-only reconstruction of both source pins; worker fixtures are synthetic."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from types import FunctionType
import unittest

import alt_deploy
import cross26_build
import lean_depth
import lean_variant
import oracle38
import port58 as p
import select37
import stack22
import tri21_deploy
import vtc22

HERE = Path(__file__).resolve().parent


def write(path, *docs):
    path.write_bytes(b"".join((json.dumps(x, sort_keys=True)+"\n").encode() for x in docs))


def receipt(pack, rank, mode):
    active, protected = pack._scope("")
    proof = [[i, k, n, 2*pack.SHAPES[k][0]*pack.SHAPES[k][1], True, True, True]
             for i, k, n in active]
    return dict(pack._summary("", pack.SHAPES), rank=rank, physical=rank+2, pid=100+rank,
                mode=mode, source=p.LIVE, packer=p.PACKER, versions=["0.30.0", "0.30.0"],
                index_sha256=pack.INDEX, tp=4, exact_roundtrips=173, checked_aliases=True,
                source_storages_released=173, restored_storages_released=173,
                registered_tensors=304, untouched_registered_tensors=131,
                proof_columns=["edge", "role", "name", "bytes", "exact", "source_expired", "back_expired"],
                proof=proof, proof_sha256=pack._digest(proof),
                protected_formats=[[name, 2] for i, k, name in protected],
                memory=dict(allocated_before=100, allocated_after=100, peak_before=110,
                            peak_after=120, sampled_peak=118, allocated_delta=0))


class TestPort58(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name).resolve()
        depth, alt, tri, base, cls.parent = [cls.root/n for n in
                                           ("depth", "alt", "tri", "tw22stack", "tw26c32")]
        files = lean_depth.render(HERE, HERE/"tw_lean.py", 6, 6)
        lean_variant.materialize(depth, files, True)
        alt_deploy.deploy(depth, alt, True)
        tri21_deploy.deploy(alt, tri, True)
        stack22.deploy(tri, base, True)
        cls.orig = cross26_build.deploy(base, cls.parent, create=True)
        cls.old = (cls.parent/"tw_live.py").read_bytes()
        cls.pack = select37.render("pack", (HERE/"pack33.py").read_bytes())
        cls.donor = cls.root/p.DONOR/"site"/"tw_live.py"
        cls.donor.parent.mkdir(parents=True)
        cls.donor.write_bytes(oracle38.plugin(cls.old.replace(p.VTC32.encode(), p.VTC64.encode()),
                                              cls.pack))
        helpers = cls.root/"tw22paper"
        helpers.mkdir()
        for name in ("cross26_build.py", "norm24_plugin.py", "cross26.py", "vtc22_coverage.py"):
            (helpers/name).write_bytes((HERE/name).read_bytes())

    def setUp(self):
        self.target = self.root/self._testMethodName
        self.doc = p.deploy(self.parent, self.target, True)

    def test_exact_native_q32_transform(self):
        self.assertEqual(self.orig["manifest_sha256"], p.PARENT)
        func = oracle38.plugin
        independent = FunctionType(func.__code__, dict(func.__globals__, LIVE=p.OLDLIVE))
        expected = independent(self.old, self.pack)
        self.assertEqual((self.target/"tw_live.py").read_bytes(), expected)
        self.assertEqual(p.embedded(expected), self.pack)
        changed = {k for k in self.orig["files"] if self.orig["files"][k] != self.doc["files"][k]}
        self.assertEqual(changed, {"tw_live.py"})
        self.assertEqual(self.old, (self.parent/"tw_live.py").read_bytes())
        self.assertFalse(any(self.target.glob("q64*")))
        self.assertEqual(p.deploy(self.parent, self.target), self.doc)

    def test_isolation(self):
        with self.assertRaises(FileExistsError):
            p.deploy(self.parent, self.target, True)
        for out in (self.parent, self.parent/"nested", self.target/"site"):
            with self.assertRaises(ValueError):
                p.deploy(self.parent, out, True)
        extra = self.target/"q64_live.py"
        extra.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "unexpected deployment"):
            p.deploy(self.parent, self.target)

    def test_drift(self):
        for path in (self.parent/p.MANIFEST, self.parent/"tw_lean.py", self.donor,
                     self.target/"vtc22.py", self.target/"tw_live.py", self.target/p.MANIFEST):
            prev = path.read_bytes()
            try:
                path.write_bytes(prev+b"\n")
                with self.assertRaises(ValueError):
                    p.deploy(self.parent, self.target)
            finally:
                path.write_bytes(prev)

    def fixture(self, mode):
        owner = self.root/(self.target.name+"-owner")
        b = owner/"candidate"
        trace, resident = b/"q38_weave", b/"q38_resident38"
        vdir = trace/"vtc22"
        for path in (vdir, resident, b/"site"):
            path.mkdir(parents=True)
        for name in p.SITE:
            (b/"site"/name).write_bytes((self.target/name).read_bytes())
        write(owner/"exit_code", 0)
        write(b/"cleanup.json", dict(server_exit=0))
        verify = mode == "verify"
        write(b/"ENTRY_PLAN.json", dict(baseline="ppas-q32-A-probe02.zpMY6PPS", simultaneous=True,
              spec=json.loads((self.target/(mode+".json")).read_bytes()), plugin_hashes=p.SITE))
        log = "".join(f"Iteration({i}): 1 context requests, {8062 if i==1 else 99} context tokens, "
                      f"1 generation requests, {2 if i==1 else 1} generation tokens, iteration elapsed time:\n"
                      for i in range(1, 71))
        (b/"server.stdout").write_bytes(log.encode())
        (b/"server.stderr").write_bytes(b"")
        layers = [i for i in range(64) if i % 4 != 3]
        hashes = {}
        pack = p.module(Path("pack38.py"), self.pack)
        for rank in range(4):
            common = dict(rank=rank, physical=rank+2, pid=100+rank)
            header = dict(common, verify=verify, buffers=6, restore="select", source=p.LIVE,
                          core=p.SITE["tw_lean.py"], capture=p.SITE["tw_capture.py"],
                          reference=p.SITE["tw_stream.py"])
            call = dict(step=1, n=8064, k=2688, calls=63)
            if verify:
                call.update(checks=189, input_checks=189, failed=[], input_failed=[])
            write(trace/f"rank-{rank}.jsonl", header, call)
            path = vdir/f"vtc22-{rank}.jsonl"
            write(path, dict(common, event="init", mode=mode, sha=p.VTC32, native=vtc22.PINS, logical=rank),
                  dict(event="bound", rank=rank, layers=layers),
                  dict(event="mixed", rank=rank, step=1, requests=2, spec=1, scheduled=8064,
                       readbacks=1, checked=48 if verify else 0, hits=layers, fallback={},
                       calls=layers, failed=[], shape=[2, 8062, 0, 2]))
            hashes[path.name] = p.digest(path.read_bytes())
            write(resident/f"rank-{rank}.json", receipt(pack, rank, mode))
        projection, direct = owner/"projection.json", owner/"direct.json"
        shared = dict(owner=owner.name, mode=mode, formal=False)
        write(projection, dict(shared, pins=p.SITE, total_mixed=70, generation_replays=[],
              eligible_steps=1, selected_rows=[8064], structural_hits_per_rank=63,
              boundary_checks=4*189 if verify else 0, true_same_input_check=verify))
        write(direct, dict(shared, steps=1, completed_steps=1, direct_calls=192,
              verified_calls=192 if verify else 0, shape_layer_counts_per_rank={"2,8062,0,2": 48},
              readbacks_per_rank=1, fallback_per_rank={}, sha256=hashes))
        return owner, projection, direct

    def test_verify_coverage(self):
        reports = self.fixture("verify")
        result = p.coverage(self.parent, self.target, *reports)
        self.assertEqual(result["exact_roundtrips"], 692)
        self.assertEqual(result["nd_restores_inferred"], 692)
        self.assertEqual(result["actual_input_checks"], 756)
        self.assertFalse(result["formal"] or result["numerical_gate_passed"] or result["performance_credit"])
        rank = reports[0]/"candidate"/"q38_resident38"/"rank-3.json"
        prev = json.loads(rank.read_bytes())
        for field in (dict(pid=100), dict(physical=2), dict(source=p.S38LIVE), dict(mode="measure"),
                      dict(checked_aliases=False), dict(exact_roundtrips=172),
                      dict(protected_formats=prev["protected_formats"][:-1])):
            write(rank, dict(prev, **field))
            with self.assertRaises((ValueError, RuntimeError)):
                p.coverage(self.parent, self.target, *reports)
        rank.unlink()
        with self.assertRaisesRegex(ValueError, "resident inventory"):
            p.coverage(self.parent, self.target, *reports)

    def test_measure_coverage(self):
        reports = self.fixture("measure")
        result = p.coverage(self.parent, self.target, *reports)
        for k in ("verified_calls", "nd_restores_inferred", "actual_input_checks", "performance_credit"):
            self.assertEqual(result[k], 0)
        data = json.loads(reports[1].read_bytes())
        write(reports[1], dict(data, total_mixed=69))
        with self.assertRaisesRegex(ValueError, "projection service"):
            p.coverage(self.parent, self.target, *reports)


if __name__ == "__main__":
    unittest.main()
