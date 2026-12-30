"""Metered CPU fixture for paired layout changes. No real device, answer or rate claims."""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import switch_ascend_settlement_cases as billing_fx
import switch_ascend_target_cases as intake
import switch_cycle_profile_cases as profiles

metering = billing_fx.billing
cycle = billing_fx.fx.cycle
digest = cycle.digest


class Worker(profiles.Worker):
    def state(self):
        return dict(super().state(), device=self.rank % self.owner.cfg["tp"])

    def stop_capture(self):
        self.stopped = True
        self.profiling = False
        path = self.folder / "kernel_details.csv"
        local = self.state()["device"]
        lines = ["Device,Name,Type,Start(ns),End(ns),synthetic"]
        for row in self.windows:
            start = row["start_ns"]
            lines.append(f"{local},AllReduce,HCCL,{start},{start + 8000},true")
        path.write_text("\n".join(lines))
        original = [dict(x, rank=local) for x in self.windows]
        proof = dict(
            run_id=self.owner.run,
            rank=self.rank,
            device=local,
            activation_sha256=self.activation,
            closed=True,
            csv_sha256=profiles.rp.profile._sha(path),
            steps_sha256=digest(original),
        )
        if self.owner.cfg["dp"] > 1:
            proof.update(
                {
                    k: self.owner.layout["ranks"][self.rank][k]
                    for k in ("physical", "local_rank", "replica", "worker_sha256")
                }
            )
        return proof


class Session(profiles.Session):
    def __init__(self, meter, run, cfg, offset):
        super().__init__(run, cfg)
        self.members = [Worker(self, i) for i in range(4)]
        self.meter = meter
        self.offset = offset

    def capture_layout(self, ranks):
        tp, dp = self.cfg["tp"], self.cfg["dp"]
        devices = self.meter.grant["resources"]
        self.layout = dict(
            settings=self.cfg,
            resources=devices,
            prompts=self.prompts,
            grant_sha256=digest(self.meter.grant),
            lease_sha256=digest(self.meter.active),
            clock_sha256=profiles.CLOCK,
            inputs_sha256=[digest([p["sha256"] for p in self.prompts[i::dp]]) for i in range(dp)],
            ranks=[
                dict(
                    rank=i,
                    device=i % tp,
                    local_rank=i % tp,
                    replica=i // tp,
                    physical=devices[i],
                    activation_sha256=row["activation_sha256"],
                    **(dict(worker_sha256=digest([self.run, i])) if dp > 1 else {}),
                )
                for i, row in enumerate(ranks)
            ],
        )
        return self.layout

    def step(self, run, phase, index):
        super().step(run, phase, index)
        tp, dp = self.cfg["tp"], self.cfg["dp"]
        for worker in self.members:
            group = self.prompts[worker.rank // tp :: dp]
            fill = phase == "prefill" or phase == "warmup" and index % 2 == 0
            worker.window.update(
                device=worker.rank % tp,
                tokens=sum(p["tokens"] for p in group) if fill else len(group),
            )
            for key in ("start_ns", "end_ns"):
                worker.window[key] += self.offset


class Funded(unittest.TestCase):
    def replace(self, stub):
        stub.start()
        self.addCleanup(stub.stop)

    def setUp(self):
        class Pair(intake.Target):
            _class_cleanups = []

        self.addCleanup(Pair.doClassCleanups)
        Pair.setUpClass()
        p = Pair.packet
        f = Pair.f
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.case = deepcopy(p["case"])
        self.refs = [
            [
                dict(id=j, prompt_sha256=digest([i, j]), answer_sha256=digest([1, 2]))
                for j in range(w["batch"])
            ]
            for i, w in enumerate(self.case["workloads"])
        ]
        catalog = dict(
            f.args["draft"]["catalog"],
            reviewed=True,
            auxiliary_layouts=f.control["bundle"]["auxiliary_layouts"],
            target_references=list(map(digest, self.refs)),
        )
        samples = [
            dict(f.sample(i + 10, 400 + i * 2, 401 + i * 2), contract=c, original={})
            for i, c in enumerate(p["contracts"])
        ]
        args = dict(
            expected_sha256=digest(p), results=samples, result_pins=list(map(digest, samples))
        )
        with patch.object(intake.cal, "rates", return_value=intake.inventory._rates(4)):
            subject = intake.handoff.assess(p, **args)["subject"]
            selection = dict(subject, reviewer_sha256=digest("fixture review"), reprofile_s=2)
            doc = intake.handoff.draft(
                p,
                **args,
                selection=selection,
                selection_sha256=digest(selection),
                catalog=catalog,
                old_original=f.path,
            )
        self.prompts = intake.host.batch.manifest(doc["profile_plan"])
        self.assertEqual(digest(self.prompts), doc["case"]["profile_prompts_sha256"])
        self.inputs = dict(
            case=doc["case"],
            review=doc["review"],
            review_sha256=digest(doc["review"]),
            source=f.args["source"],
            target=f.args["target"],
            catalog=catalog,
        )
        self.activations = {}
        self.profiles = []
        self.calls = []
        self.grant = billing_fx._grant(
            resources=p["resources"],
            hardware_sha256=p["hardware_sha256"],
            review_sha256=self.inputs["review_sha256"],
        )
        self.meter = metering.Settlement(
            self.root, grant=self.grant, grant_sha256=digest(self.grant), approve=self.approve
        )
        self.book = cycle.dispatch.prepare(**self.inputs)["reserves"]
        self.allocation = self.meter.allocation_for(self.book)
        self.replace(
            patch.object(profiles, "IDENTITY", doc["review"]["new_native"]["runtime_sha256"])
        )
        self.replace(patch.object(profiles, "CLOCK", self.meter.clock_sha256))
        self.runtime()

    def runtime(self):
        self.authorize = self.meter.authorize
        self.settle_screen = self.meter.settle_screen
        self.settle_reprofile = self.meter.settle_reprofile
        self.audit = self.meter.observe

    def approve(self, request):
        self.calls.append(request["action"])
        return digest(request)

    def open_profile(self, name, settings):
        sess = Session(self.meter, name, settings, len(self.profiles) * 10000000)
        sess.prompts = deepcopy(self.prompts)
        self.profiles.append(sess)
        return self.meter.profile(sess, name)

    def activate(self, *args):
        return self.meter.screen(self.screen, *args)

    @contextmanager
    def screen(self, arm, cfg, sid):
        self.activations[sid] = arm
        proof = dict(
            activation=cfg,
            sample_id=sid,
            runtime_sha256=profiles.IDENTITY,
            rank_proofs={str(i): digest([sid, i]) for i in range(4)},
        )
        try:
            yield proof
        finally:
            proof["released"] = True

    def stream(self, i, key, sid, deadline, stop):
        yield dict(token_id=1)
        yield dict(token_id=2)
        yield dict(
            id=key,
            sample_id=sid,
            finish="stop",
            input_tokens=self.case["workloads"][i]["input_tokens"],
            prompt_sha256=self.refs[i][key]["prompt_sha256"],
        )

    def invoke(self, **kwargs):
        original = cycle.joint.evidence._batch

        def batch(stream, sid, *args):
            data = original(stream, sid, *args)
            # Miss the first hypothesis and keep a second candidate affordable.
            scale = 1 if self.activations[sid] == "control" else 2
            time.sleep(0.007)
            for row in data:
                row.update(first_ms=scale, last_ms=scale * 2, end_ms=scale * 3)
            return data

        with patch.object(cycle.joint.evidence, "_batch", batch):
            return cycle.run(
                self.root,
                inputs=self.inputs,
                runtime=self,
                references=self.refs,
                study="trial",
                allocation=self.allocation,
                policy=dict(output_mode="natural"),
                diagnostic_only=True,
                **kwargs,
            )

    def test_paid_screen_changes_layout_and_replays_without_another_charge(self):
        result = self.invoke(max_trials=1, max_sections=0)
        self.assertEqual(result["action"], "paused")
        self.assertEqual([p.cfg["dp"] for p in self.profiles], [1, 2])
        self.assertIn("profile_update_sha256", result["next_request"])
        self.assertEqual(self.calls, ["baseline", "screen_and_reprofile"])
        self.assertFalse(self.meter.report()["pending"])
        before = self.meter.report()
        self.meter = metering.Settlement(
            self.root,
            grant=self.grant,
            grant_sha256=digest(self.grant),
            approve=self.approve,
            allocation=self.allocation,
        )
        self.runtime()
        replay = self.invoke(max_trials=0, max_sections=0, expected_sha256=result["screen_sha256"])
        self.assertEqual(replay, result)
        self.assertEqual(self.meter.report(), before)
        self.assertEqual(self.calls, ["baseline", "screen_and_reprofile"])
        more = self.invoke(max_trials=1, max_sections=0, expected_sha256=result["screen_sha256"])
        self.assertEqual(len(more["steps"]), 2)
        self.assertEqual(self.calls, ["baseline", "screen_and_reprofile", "screen_and_reprofile"])
        self.assertEqual(more["steps"][1]["candidate"], result["next_request"]["candidate"])
        self.assertFalse(self.meter.report()["pending"])
        settled = self.meter.report()
        charges = list(self.calls)
        first = self.root / "studies" / "trial" / "trial-0000" / "after" / "raw"
        original = first / "rank-0" / "kernel_details.csv"
        original.write_bytes(original.read_bytes().replace(b"AllReduce", b"Broadcast"))
        with self.assertRaises(ValueError):
            self.invoke(max_trials=0, max_sections=0, expected_sha256=more["screen_sha256"])
        self.assertEqual(self.calls, charges)
        self.assertEqual(self.meter.report(), settled)
