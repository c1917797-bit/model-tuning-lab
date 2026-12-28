"""Local checks for the new diagnostic only. No imports of accelerator stacks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import sequence366 as chain
import stable366 as job


def read(path):
    return json.loads(path.read_bytes())


class Scheduler(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.work = self.root/"stable365"
        self.work.mkdir()
        (self.work/"plan64.json").write_text(json.dumps({"wheel":job.SHA}))
        self.robot = NS(q=NS(D=self.root/"recordings"), read=read)
        self.cfg = patch.multiple(chain, HERE=self.work, ROOT=self.root)
        self.cfg.start()
        self.addCleanup(self.cfg.stop)

    def test_skip_repetition_when_incomplete_or_unexpected(self):
        for admitted, ordered in [(True,False),(False,True),(False,False)]:
            (self.work/"q64-b1.json").write_text(json.dumps(
                dict(full_admission=admitted,http_matches_expected=ordered)))
            with patch.object(chain.sp,"run") as send, patch.object(chain,"record") as events:
                self.assertFalse(chain.run_stage(self.robot,{},'p',64,2))
                send.assert_not_called()
                self.assertEqual(events.call_args.args[0],"not_admitted")

    def test_refuse_to_rerun_existing_owner(self):
        (self.root/(job.label(64,1,"p")+".existing")).mkdir()
        with patch.object(chain.sp,"run") as send, self.assertRaisesRegex(ValueError,"existing stage"):
            chain.run_stage(self.robot,{},"p",64,1)
        send.assert_not_called()

    def test_refuse_to_rerun_after_disconnected_scheduler(self):
        stage=self.root/".main-state"/("tp4-"+job.label(64,1,"p")+".started")
        stage.mkdir(parents=True)
        with patch.object(chain.sp,"run") as send, self.assertRaisesRegex(ValueError,"existing stage"):
            chain.run_stage(self.robot,{},"p",64,1)
        send.assert_not_called()

    def test_no_other_profiles_or_extra_repetitions(self):
        self.assertEqual(len({job.label(k,i,"pin") for k in (64,32) for i in (1,2)}),4)
        for k,i in [(64,3),(64,0),(16,1)]:
            with self.assertRaisesRegex(ValueError,"diagnostic only"):
                job.label(k,i,"pin")

    def test_no_arm_a_replacement(self):
        for k in (32,64):
            d=self.root/"tw202-pairs.byqoKWRE"
            d.mkdir(exist_ok=True)
            (d/f"report{k}.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"formal evidence"):
                job.frozen(NS(q=NS(E=self.root)),k,1)

    def test_candidate_replaces_actual_spec_and_restores_it(self):
        old = object()
        module = NS(spec=old, HERE="old", label=None)
        with patch.object(job,"spec",return_value="candidate") as target:
            with job.candidate(module, "stage", "files"):
                self.assertEqual(module.spec("t","plan","dst",1937,"pin","clock"),"candidate")
                target.assert_called_once_with("t","plan","files","dst",1937,"pin","clock")
                self.assertEqual(module.label(64),"stage")
        self.assertIs(module.spec, old)
        self.assertEqual(module.HERE, "old")

    def test_reject_legacy_deployment_before_start(self):
        delta = dict(Q38_WEAVE_MODE="measure", PYTHONPATH=str(job.HERE/"site"),
                     VLLM_PLUGINS="ascend,q38_weave", Q38_WEAVE_DIR="private")
        record = dict(wheel=job.SHA,arm="B",intent="bounded-burst",plugin_env=delta)
        job.verify_deployment(record,delta)
        for legacy, env in [(dict(release=job.PARENT), delta),
                             (record,dict(delta,Q38_WEAVE_MODE="verify")),
                             (record,dict(delta,PYTHONPATH="old/site")),
                             (dict(record,wheel=job.PARENT),delta)]:
            with self.assertRaisesRegex(ValueError,"stale service"):
                job.verify_deployment(legacy,env)

    def test_refuse_a_different_wheel(self):
        (self.work/job.WHL).write_bytes(b"other")
        with patch.object(job,"HERE",self.work), self.assertRaisesRegex(ValueError,"candidate"):
            job.payload(None)
