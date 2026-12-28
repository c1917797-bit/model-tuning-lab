"""Offline tests for the two outstanding natural-capacity controls."""
import math
import json
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import resume363 as resume


class Budget(unittest.TestCase):
    def test_strict_stage_limits_before_integer_conversion(self):
        for stage, limit in (("wait", 2850), ("run", 2750)):
            for seconds in (limit + 1, limit + 0.25, math.nextafter(limit, math.inf)):
                with self.subTest(stage=stage, seconds=seconds):
                    self.assertIs(type(resume.budget(seconds, stage)), int)
            for seconds in (-1, 0, limit - 1, math.nextafter(limit, -math.inf), limit):
                with self.subTest(stage=stage, seconds=seconds):
                    with self.assertRaises(ValueError):
                        resume.budget(seconds, stage)

    def test_invalid_budget_or_unknown_stage(self):
        for stage in ("wait", "run"):
            for seconds in (None, True, "3600", 3600 + 0j, math.nan, math.inf, -math.inf):
                with self.subTest(stage=stage, seconds=seconds):
                    with self.assertRaises(ValueError):
                        resume.budget(seconds, stage)
        for stage in (None, "", "WAIT", "run ", "audit", 1):
            with self.subTest(stage=stage):
                with self.assertRaises(ValueError):
                    resume.budget(3600, stage)


class Resume(unittest.TestCase):
    def test_only_missing_rounds(self):
        self.assertEqual(resume.select_round(2), "tw-natural363-r2")
        self.assertEqual(resume.select_round(1), "tw-natural363-r1")
        for index in (3, 0, -1, None, False, True, 1.0, 2.0, "1", "2"):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    resume.select_round(index)

    def test_retry_only_before_admission_without_owner(self):
        accepted = {(0, 1, True): "audit", (75, 0, False): "retry"}
        for args in product((0, 75, 1, 124, 137, 143, 255, -9), (-1, 0, 1, 2), (False, True)):
            with self.subTest(args=args):
                if args in accepted:
                    self.assertEqual(resume.disposition(*args), accepted[args])
                else:
                    with self.assertRaises(ValueError):
                        resume.disposition(*args)

    def test_missing_or_coerced_receipt_fields_are_not_evidence(self):
        for rc, owners, admitted in ((0, 1, True), (75, 0, False)):
            invalid = (
                (None, owners, admitted), (str(rc), owners, admitted),
                (float(rc), owners, admitted), (False, owners, admitted),
                (rc, None, admitted), (rc, bool(owners), admitted),
                (rc, float(owners), admitted), (rc, str(owners), admitted),
                (rc, owners, None), (rc, owners, int(admitted)),
                (rc, owners, str(admitted)),
            )
            for args in invalid:
                with self.subTest(args=args):
                    with self.assertRaises(ValueError):
                        resume.disposition(*args)


class ReceiptTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.new = self.base/"new"
        self.new.mkdir()
        self.tools = self.new/"tw363"
        self.tools.mkdir()
        self.state = self.base/".main-state"
        self.state.mkdir()
        self.label = resume.select_round(2)+"-abcdefghij"
        self.window = dict(boot_id="boot",boottime_start_seconds=11,boottime_stop_seconds=80)
        q = SimpleNamespace(D=self.base/"archive",E=self.base/"old",MAIN=self.base/"scheduler",
                            save=lambda path,value:path.open("x").close())
        self.reader = SimpleNamespace(q=q,read=lambda path:json.loads(path.read_bytes()))

    def test_receipt_requires_admission_exit_clock_and_one_owner(self):
        trace = self.state/("tp4-"+self.label+".abc")
        trace.mkdir()
        run = lambda:resume.terminal(self.reader,self.new,self.label,self.window)
        with self.assertRaises(ValueError):
            run()
        adm = trace/"admission.json"
        adm.write_text(json.dumps(dict(mode="tp4",boot_id="boot",at_boottime=14)))
        with self.assertRaises(FileNotFoundError):
            run()
        exit_file = trace/"native_exit.json"
        exit_file.write_text(json.dumps(dict(status=0,target_boottime=79)))
        with self.assertRaises(ValueError):
            run()
        (self.new/(self.label+".A")).mkdir()
        self.assertEqual(run(),trace.name)
        for field,value in (("boot_id","other"),("boottime_stop_seconds",78),("boottime_start_seconds",15)):
            with self.assertRaises(ValueError):
                resume.terminal(self.reader,self.new,self.label,dict(self.window,**{field:value}))
        (self.new/(self.label+".B")).mkdir()
        with self.assertRaises(ValueError):
            run()

    def test_expired_before_any_poll_or_model_load(self):
        with patch.object(resume,"remaining",side_effect=ValueError("expired")), \
                patch.object(resume,"verify") as verify, patch.object(resume.sp,"run") as call, \
                patch.object(resume.sp,"check_output") as query:
            with self.assertRaisesRegex(ValueError,"expired"):
                resume.dispatch(self.reader,2,"0"*64,self.window,self.label)
            verify.assert_not_called()
            query.assert_not_called()
            call.assert_not_called()

    def test_prior_root_denied(self):
        with self.assertRaisesRegex(ValueError,"new root"):
            resume.scope(self.reader,self.new,"0"*64)
        self.reader.q.E = self.new
        with patch.object(resume,"HERE",self.tools), self.assertRaisesRegex(ValueError,"new root"):
            resume.scope(self.reader,self.new,"0"*64)

    def test_disconnect_requires_positive_denial(self):
        claim = dict(round=2,stage=self.label,pid=2147483645,ticks=4)
        (self.tools/"r2.0.claim.json").write_text(json.dumps(claim))
        trace = self.state/("tp4-"+self.label+".abc")
        trace.mkdir()
        with patch.object(resume,"HERE",self.tools):
            check = lambda:resume.previous_attempts(self.reader,2,self.state,self.label)
            self.assertEqual(check(),1)  # log not opened, so MAIN was not invoked
            log = self.tools/"r2.0.log"
            log.write_text("")
            with self.assertRaises(ValueError):
                check()
            log.write_text("scheduler_evidence="+str(trace))
            with self.assertRaises(FileNotFoundError):
                check()
            (trace/"admission_denied.json").write_text('{"status":75}')
            self.assertEqual(check(),1)
            (trace/"admission.json").write_text("{}")
            with self.assertRaises(ValueError):
                check()

    def test_prior_window_can_only_supply_completed_r2(self):
        prior = self.base/"previous"
        stage = prior/"tw363"
        stage.mkdir(parents=True)
        owner = prior/(self.label+".one")
        owner.mkdir()
        (stage/"launch.sha256").write_text("test-only")
        with patch.object(resume,"HERE",self.tools),patch.object(resume,"digest",return_value=resume.READER), \
                patch.object(resume.sp,"check_output") as audit:
            with self.assertRaisesRegex(ValueError,"existing owner"):
                resume.prerequisites(self.new,2)
            audit.assert_not_called()
            audit.return_value = json.dumps(dict(round=2,audit=dict(owner=owner.name)))
            resume.prerequisites(self.new,1)
            self.assertEqual(audit.call_args.args[0][-3:-1],["audit","2"])
            audit.return_value = json.dumps(dict(round=2,audit=dict(owner="other")))
            with self.assertRaises(ValueError):
                resume.prerequisites(self.new,1)

    def test_status_75_requires_no_admission_and_an_explicit_denial(self):
        # All files and timings are local test doubles. No subprocess is launched.
        responses = []
        def fake(cmd,stdout,stderr):
            rc = responses.pop(0)
            trace = self.state/("tp4-"+self.label+"."+str(len(responses)))
            trace.mkdir()
            stdout.write("scheduler_evidence="+str(trace)+"\n")
            if rc==75:
                (trace/"admission_denied.json").write_text('{"status":75}')
            else:
                (trace/"admission.json").write_text("{}")
                (self.new/(self.label+".one")).mkdir()
            return SimpleNamespace(returncode=rc)
        info = "".join(f"No running processes found in NPU {i}\n" for i in range(2,6))
        with patch.object(resume,"HERE",self.tools),patch.object(resume,"remaining",return_value=4000), \
                patch.object(resume,"verify"),patch.object(resume,"scope"), \
                patch.object(resume.time,"sleep",side_effect=[None]),patch.object(resume.sp,"check_output",side_effect=[info,info]), \
                patch.object(resume.sp,"run",side_effect=fake) as run, \
                patch.object(Path,"read_text",autospec=True,side_effect=self._read_text):
            responses.extend([75,0])
            resume.dispatch(self.reader,2,"0"*64,self.window,self.label)
            self.assertEqual(run.call_count,2)
            with self.assertRaisesRegex(ValueError,"existing owner"):
                resume.dispatch(self.reader,2,"0"*64,self.window,self.label)
            self.assertEqual(run.call_count,2)

    @staticmethod
    def _read_text(path,*args,**kwargs):
        if path.as_posix().endswith("/proc/self/stat"):
            return "123 (owner) "+"1 "*20
        return path.read_bytes().decode()


if __name__ == "__main__":
    unittest.main()
