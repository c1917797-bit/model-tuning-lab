"""Local S290 tests. No MAIN, worker, device, or yyp files are used."""
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import call, patch

# The deployment injects its own sealed 0.2.1 reader. Fail if a local test
# inadvertently tries to audit real worker logs through this empty module.
with patch.object(sys, "path", sys.path.copy()), patch.dict(
        sys.modules, {"receipt264": ModuleType("receipt264")}):
    import serial290 as s


def example(i):
    task = "GSM8K" if i < 11 else "HumanEval"
    count = (128,) * 10 + (39, 128, 36)
    binding = dict(profile=64, task=task, index=i, count=count[i],
                   wheel=s.release.WHEEL, plugins={"module": "new"},
                   owner="native", native="entry", receipt="seal",
                   command="argv", environment="env")
    pids = [301, 302, 303, 304]
    proof = dict(pids=pids, guard=[dict(pid=p) for p in pids],
                 cache_tokens=735281, mixed_events=0, direct_calls=0, resident=692)
    row = dict(binding=deepcopy(binding), proof=proof, exact=count[i],
               tokens=2*count[i], correct=count[i]-1, owner=s.tag(64, i)+".job",
               same_answers_reuse_frozen_verdict=True, formal=False)
    return row, binding


class Shards(unittest.TestCase):
    def test_order_and_counts(self):
        self.assertEqual(s.ORDER, (11, 12, *range(11)))
        totals = dict(GSM8K=0, HumanEval=0)
        for i in s.ORDER:
            row, binding = example(i)
            n = binding["count"]
            for correct, tokens in [(0, n), (n, 2048*n)]:
                s.validate(dict(row, correct=correct, tokens=tokens), binding, i)
            totals[binding["task"]] += n
        self.assertEqual(totals, dict(GSM8K=1319, HumanEval=164))
        for k, i in [(32, 0), (64, -1), (64, 13)]:
            with self.assertRaisesRegex(ValueError, "arm"):
                s.tag(k, i)

    def test_wrong_arm_and_incomplete_evidence(self):
        for i in (0, 10, 11, 12):
            row, binding = example(i)
            n = binding["count"]
            wrong = "HumanEval" if i < 11 else "GSM8K"
            for change in (dict(profile=32), dict(index=i+1), dict(wheel="old"),
                           dict(task=wrong), dict(count=n-1)):
                altered = dict(binding, **change)
                with self.subTest(i=i, change=change), self.assertRaises(ValueError):
                    s.validate(dict(row, binding=altered, exact=altered["count"]), altered, i)
            for change in (dict(binding=dict(binding, native="other")), dict(exact=n-1),
                           dict(owner=s.tag(64, i)+"other.job"), dict(formal=True),
                           dict(same_answers_reuse_frozen_verdict=False),
                           dict(tokens=n-1), dict(tokens=2048*n+1),
                           dict(correct=-1), dict(correct=n+1)):
                with self.subTest(i=i, change=change), self.assertRaises(ValueError):
                    s.validate(dict(row, **change), binding, i)
            for change in (dict(resident=691), dict(mixed_events=1), dict(direct_calls=1),
                           dict(guard=row["proof"]["guard"][:3]), dict(pids=[1, 2, 3, 3]),
                           dict(cache_tokens=735280)):
                with self.subTest(i=i, change=change), self.assertRaises(ValueError):
                    s.validate(dict(row, proof=dict(row["proof"], **change)), binding, i)

    def test_candidate_entry(self):
        t = SimpleNamespace(h=SimpleNamespace(BASE="ascend"))
        plan = dict(wheel=s.release.WHEEL, concurrency=1, argv=[])
        env = dict(VLLM_PLUGINS="ascend,q38_weave", PYTHONPATH=str(s.release.RELEASE/"site"))
        with patch.object(s, "ENTRY", return_value=(plan.copy(), env)):
            self.assertEqual(s.entry(t, None, 64, None, 0, "pin")[0]["stage"],
                             "S290-unified-021-Q64-serial")
        for p, e in [(dict(plan, wheel="old"), env), (dict(plan, concurrency=32), env),
                     (dict(plan, argv=["--num-gpu-blocks-override", "892"]), env),
                     (plan, dict(env, VLLM_PLUGINS="ascend")), (plan, dict(env, PYTHONPATH="old"))]:
            with patch.object(s, "ENTRY", return_value=(p, e)), self.assertRaises(ValueError):
                s.entry(t, None, 64, None, 0, "pin")

    def test_original_a_and_prelaunch_binding(self):
        row, binding = example(11)
        prev = dict(binding, wheel="old", plugins={"module": "old"})
        docs = {s.PARENT/"bindings64.json": {11: prev}, s.CLAIM: {"launch": "pin"},
                s.HERE/"identity.json": {"launch": "pin"}, s.HERE/"binding-11.json": binding}

        def run():
            with ExitStack() as stack:
                s.child(stack, "run", "pin", 11)

        with patch.object(s.old, "setup", return_value=("model",)), \
                patch.object(s.old, "qualify", return_value=(("data", None, []), binding)), \
                patch.object(s.r, "bound"), patch.object(s.q, "read", side_effect=docs.__getitem__), \
                patch.object(s.old.u, "serve") as serve:
            for key in ("owner", "native", "receipt", "command", "environment"):
                with patch.dict(prev, {key: "changed"}), self.assertRaisesRegex(ValueError, "original A"):
                    run()
            for path in (s.CLAIM, s.HERE/"identity.json", s.HERE/"binding-11.json"):
                with patch.dict(docs, {path: {}}), self.assertRaisesRegex(ValueError, "launch plan"):
                    run()
            serve.assert_not_called()
            run()
            serve.assert_called_once_with("model", "data", 64, "pin")


class Seals(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        here, parent, series, wheel = [root/name for name in
                                      ("tw290-release.test", "old", "series", "wheel")]
        for path in (here, parent, series, wheel):
            path.mkdir()
        for name in ("serial209.py", "trial264.py", "receipt264.py", "trial211.py", "trial212.py"):
            (here/name).write_bytes(name.encode())
            ((parent if name == "serial209.py" else series)/name).write_bytes(name.encode())
        for mod, opts in [(s, dict(HERE=here, PARENT=parent, SERIES=series)),
                          (s.host, dict(NEW=root)), (s.r, dict(HOME={64: Path.cwd()})),
                          (s.release, dict(HERE=here, RELEASE=wheel))]:
            stack.enter_context(patch.multiple(mod, **opts))
        # Skip only the Linux sha256sum subprocess. Exercise the report pin,
        # parent source comparison and terminal receipts on real files.
        self.checked = stack.enter_context(patch.object(s.q, "checked"))
        self.report = wheel/"report64.json"
        s.q.save(self.report, dict(formal=True, wheel=s.release.WHEEL,
                                  timing=dict(median_gain_pct=10), pairs=[1, 2, 3]))
        digest = sha256(self.report.read_bytes()).hexdigest()
        stack.enter_context(patch.object(s, "MEASURE", digest))
        s.q.save(wheel/"terminal.json", dict(report=digest, timing_only=True))
        s.q.save(parent/"terminal.json", dict(formal=False, reason="serial-collected-review-required"))
        s.q.save(series/"terminal.json", dict(completed=[17, 116], formal=False, lossless=False))

    def test_chain_and_immutable_report(self):
        s.bind(None, "launch")
        self.assertEqual(self.checked.call_args_list, [call(s.HERE, "launch"),
                         call(s.PARENT, s.OLD), call(s.SERIES, s.PIN)])
        with self.assertRaises(FileExistsError):
            s.q.save(self.report, {})
        self.report.write_bytes(self.report.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError, "changed report64"):
            s.bind(None, "launch")

    def test_tampered_parent_or_terminal(self):
        for path, error in [(s.HERE/"serial209.py", "parent code"),
                            (s.HERE/"receipt264.py", "parent code"),
                            (s.PARENT/"terminal.json", "qualification"),
                            (s.SERIES/"terminal.json", "qualification"),
                            (s.release.RELEASE/"terminal.json", "qualification")]:
            raw = path.read_bytes()
            path.write_bytes(b"{}")
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, error):
                s.bind(None, "launch")
            path.write_bytes(raw)

    def test_timing_gate(self):
        report = s.q.read(self.report)
        read = s.q.read
        for change in (dict(formal=False), dict(wheel="old"), dict(pairs=[1, 2]),
                       dict(timing=dict(median_gain_pct=9.999))):
            def altered(path):
                return dict(report, **change) if path == self.report else read(path)
            with self.subTest(change=change), patch.object(s.q, "read", side_effect=altered), \
                    self.assertRaisesRegex(ValueError, "qualification"):
                s.bind(None, "launch")


if __name__ == "__main__":
    unittest.main()
