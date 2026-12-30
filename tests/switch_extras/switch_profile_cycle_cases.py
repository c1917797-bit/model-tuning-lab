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
        dp, tp = self.owner.cfg["dp"], self.owner.cfg["tp"]
        return dict(
            super().state(),
            device=self.rank % tp,
            local_rank=self.rank % tp,
            replica=self.rank // tp,
            physical=self.owner.meter.grant["resources"][self.rank],
            **(dict(worker_sha256=digest([self.owner.run, self.rank])) if dp > 1 else {}),
        )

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


class FundedFixture(unittest.TestCase):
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
        self.after_baseline = self.meter.after_baseline
        self.recover_failed_reprofile = self.meter.recover_failed_reprofile
        self.pending_reprofile_retry = self.meter.pending_reprofile_retry
        self.settle_screen = self.meter.settle_screen
        self.settle_reprofile = self.meter.settle_reprofile
        self.failed_reprofile = self.meter.failed_reprofile
        self.recover_paired_reprofile = self.meter.recover_paired_reprofile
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

    def _restart(self):
        self.meter = metering.Settlement(
            self.root,
            grant=self.grant,
            grant_sha256=digest(self.grant),
            approve=self.approve,
            allocation=self.allocation,
        )
        self.runtime()

    def _skew(self, **kw):
        original = Session.step

        def step(owner, run, phase, index):
            original(owner, run, phase, index)
            if owner.cfg["dp"] == 2 and phase == "decode":
                # TP ranks within each replica overlap. The second replica
                # starts only after the first has completed this same step.
                for w in owner.members[2:]:
                    w.window["start_ns"] += 12_000
                    w.window["end_ns"] += 12_000

        with patch.object(Session, "step", step):
            result = self.invoke(max_trials=1, max_sections=0, **kw)
        self.assertEqual(result["action"], "reprofile_review")
        failed = result["reprofile_failure"]
        self.assertEqual(failed["reason"], "cross_replica_skew")
        self.assertEqual(failed["phase"], "decode")
        self.assertEqual(failed["allocation_sha256"], digest(self.meter._source))
        self.assertEqual(
            failed["failed_card_ns"], self.meter.report()["by_purpose_card_ns"]["reprofile"]
        )
        self.assertFalse(result["steps"])
        self.assertFalse(self.meter.assert_released()["pending"])
        return result

    def _review(self, pending):
        pin = pending["reprofile_failure"]["attempt_sha256"]
        review = dict(
            allow_retry=True,
            reviewed_ns=time.perf_counter_ns(),
            review_sha256=digest(["independent test review", pin]),
            attempt_sha256=pin,
        )
        return dict(
            expected_sha256=pending["screen_sha256"], reprofile_review=(review, digest(review))
        )


class Funded(FundedFixture):
    def test_paid_skew_twice_retry_after_restart_never_reissues_screen(self):
        self.replace(patch.object(profiles, "CLOCK", digest("rank realtime clock")))
        first = self._skew()
        original = deepcopy(self.activations)
        self.assertEqual(self.calls, ["baseline", "screen_and_reprofile"])
        original_cost = self.meter.report()
        self._restart()
        self.assertEqual(
            self.invoke(max_trials=0, max_sections=0, expected_sha256=first["screen_sha256"]),
            first,
        )
        self.assertEqual(self.meter.report(), original_cost)
        self.assertEqual(self.calls, ["baseline", "screen_and_reprofile"])
        with (
            patch.object(self, "activate", side_effect=AssertionError("repeated activation")),
            patch.object(self, "stream", side_effect=AssertionError("repeated screen")),
        ):
            approval = self._review(first)
            second = self._skew(**approval)
            self.assertEqual(second["reprofile_failure"]["count"], 2)
            self.assertNotEqual(first["screen_sha256"], second["screen_sha256"])
            self._restart()
            with self.assertRaisesRegex(ValueError, "different cycle head"):
                self.invoke(max_trials=1, max_sections=0, **approval)
            with self.assertRaisesRegex(ValueError, "invalid failed capture review"):
                self.invoke(
                    max_trials=1,
                    max_sections=0,
                    expected_sha256=second["screen_sha256"],
                    reprofile_review=approval["reprofile_review"],
                )
            done = self.invoke(max_trials=1, max_sections=0, **self._review(second))
            self.assertEqual(len(done["steps"]), 1)
            self.assertIn("profile_update_sha256", done["next_request"])
            self.assertEqual(self.activations, original)
        self.assertEqual(
            self.calls, ["baseline", "screen_and_reprofile", "reprofile_only", "reprofile_only"]
        )
        self.assertEqual(len({p.run for p in self.profiles}), 4)
        settled = self.meter.assert_released()
        self.assertEqual(settled["settlements"], 5)
        self.assertEqual(
            settled["by_purpose_card_ns"]["screen"], original_cost["by_purpose_card_ns"]["screen"]
        )
        (parent,) = self.meter._source["leases"]
        child = parent["reprofile"]
        self.assertEqual(
            settled["by_purpose_card_ns"]["reprofile"],
            second["reprofile_failure"]["failed_card_ns"]
            + child["devices"] * (child["end_ns"] - child["start_ns"]),
        )
        self.assertEqual(len(parent["reprofile_failures"]), 2)
        self._restart()
        self.assertEqual(
            self.invoke(max_trials=0, max_sections=0, expected_sha256=done["screen_sha256"]), done
        )
        self.assertEqual(self.meter.report(), settled)
        markers = list((self.root / "studies" / "trial" / "attempts").glob("*.reprofile-*.attempt"))
        self.assertEqual(len(markers), 2)
        previous = markers[0].read_bytes()
        markers[0].write_text(digest("different source"), encoding="ascii")
        with self.assertRaisesRegex(ValueError, "different reprofile reservation"):
            self.invoke(max_trials=0, max_sections=0, expected_sha256=done["screen_sha256"])
        markers[0].write_bytes(previous)
        # Replacing a failed original must also invalidate replay of a later success.
        incident = self.root / "studies" / "trial" / "trial-0000" / "reprofile-incident.json"
        data = incident.read_bytes()
        self.assertIn(b"cross_replica_skew", data)
        incident.write_bytes(data.replace(b"cross_replica_skew", b"accepted"))
        with self.assertRaises(ValueError):
            self.invoke(max_trials=0, max_sections=0, expected_sha256=done["screen_sha256"])
        self.assertEqual(self.meter.report(), settled)

    def test_retry_needs_review_budget_and_new_authorization_before_any_launch(self):
        pending = self._skew()
        original = self.meter.report()
        args = self._review(pending)
        review, pin = args["reprofile_review"]
        for invalid in (
            dict(args, reprofile_review=(review, digest("different"))),
            dict(args, expected_sha256=None),
            dict(args, reprofile_review=(dict(review, allow_retry=False), pin)),
        ):
            with self.assertRaisesRegex(ValueError, "independent retry review"):
                self.invoke(max_trials=1, max_sections=0, **invalid)
        with patch.object(self.meter, "approve", return_value=None):
            with self.assertRaisesRegex(ValueError, "unapproved action"):
                self.invoke(max_trials=1, max_sections=0, **args)
        self.assertEqual(self.meter.report(), original)
        self.assertEqual(len(self.profiles), 2)
        self.assertEqual(self.calls, ["baseline", "screen_and_reprofile"])
        self.assertEqual(self.invoke(max_trials=1, max_sections=0), pending)
        self.assertEqual(self.meter.report(), original)

    def _boundary(self, shortfall):
        # The calibrated four-section protocol and the next draw are both protected.
        # Only the lease clock is synthetic. All quotes, decisions and
        # settlements are produced and replayed by the production path.
        import switch_ascend_lease as lease

        seconds = dict(baseline=2, screen=44, reprofile=1)
        next_draw = 175_835_030_642
        formal = 48_252_147_314_688
        quote = 8_000_000_000
        paid = 4 * sum(seconds.values()) * 10**9
        self.grant.update(
            limit_ns=paid + next_draw + formal + quote - shortfall,
            allocation_sha256=digest(["budget boundary", shortfall]),
        )
        self.meter = metering.Settlement(
            self.root, grant=self.grant, grant_sha256=digest(self.grant), approve=self.approve
        )
        self.allocation = self.meter.allocation_for(self.book)
        self.runtime()

        class Clock:
            time_ns = staticmethod(time.time_ns)
            get_clock_info = staticmethod(time.get_clock_info)
            tick = time.perf_counter_ns()

            @classmethod
            def perf_counter_ns(cls):
                # Each scored arm spans at least its 6 ms completion floor.
                active = self.meter.active
                cls.tick += 8_000_000 if active and active["purpose"] == "screen" else 1000
                return cls.tick

        def close(proof, **kw):
            active = self.meter.active
            end = active["start_ns"] + seconds[active["purpose"]] * 10**9
            tick = 8_000_000 if active["purpose"] == "screen" else 1000
            self.assertLess(Clock.tick, end - tick)
            Clock.tick = end - tick
            return metering.Settlement.finish(self.meter, proof, **kw)

        self.replace(patch.object(lease, "time", Clock))
        self.replace(patch.object(metering, "_now", Clock.perf_counter_ns))
        self.replace(patch.object(self.meter, "finish", close))
        pending = self._skew()
        self.assertEqual(self.meter.report()["settled_card_ns"], paid)
        self.assertEqual(pending["post_baseline_limit_ns"], self.grant["limit_ns"] - 8_000_000_000)
        self._restart()
        self.replace(patch.object(self.meter, "finish", close))
        original = self.meter.report()
        args = self._review(pending)
        review = dict(args["reprofile_review"][0], reviewed_ns=Clock.perf_counter_ns())
        args.update(reprofile_review=(review, digest(review)))
        result = self.invoke(max_trials=1, max_sections=0, **args)
        if shortfall:
            self.assertEqual(result["action"], "insufficient_reprofile_budget")
            self.assertEqual(result["reprofile"]["free_ns"], quote - shortfall)
            self.assertEqual(result["reprofile"]["extra_ns"], quote)
            self.assertEqual(self.meter.report(), original)
            self.assertEqual(self.calls, ["baseline", "screen_and_reprofile"])
            self.assertEqual(result["screen_sha256"], pending["screen_sha256"])
        else:
            self.assertEqual(len(result["steps"]), 1)
            self.assertEqual(self.calls[-1], "reprofile_only")
            self.assertEqual(self.meter.assert_released()["settlements"], 4)
        return result

    def test_paid_baseline_one_ns_short_stops_retry_before_authorization(self):
        self._boundary(1)

    def test_paid_baseline_exact_balance_preserves_protocol_and_admits_retry(self):
        self._boundary(0)

    def _after_crash(self, count):
        self._restart()
        original = self.meter.report()
        self.assertEqual(original["settlements"], count + 2)
        with patch.object(
            self, "recover_failed_reprofile", side_effect=AssertionError("read-only")
        ):
            hold = self.invoke(max_trials=0, max_sections=0)
            self.assertEqual(hold["action"], "interrupted")
            self.assertEqual(self.invoke(max_trials=1, max_sections=0), hold)
        self.assertEqual(self.meter.report(), original)
        with patch.object(self, "open_profile", side_effect=AssertionError("work on recovery")):
            recovered = self.invoke(
                max_trials=1, max_sections=0, expected_sha256=hold["screen_sha256"]
            )
        self.assertEqual(recovered["action"], "reprofile_review")
        self.assertNotEqual(recovered["screen_sha256"], hold["screen_sha256"])
        self.assertEqual(recovered["reprofile_failure"]["count"], count)
        self.assertEqual(
            recovered["reprofile_failure"]["allocation_sha256"], digest(self.meter._source)
        )
        new_cost = self.meter.assert_released()
        for key in ("settled_card_ns", "by_purpose_card_ns", "settlements"):
            self.assertEqual(new_cost[key], original[key])
        self.assertEqual(self.invoke(max_trials=0, max_sections=0), recovered)
        self.assertEqual(self.meter.report(), new_cost)
        return recovered

    def test_paid_exit_recovery_before_registration_and_after_retry_registration(self):
        class PowerLoss(BaseException):
            pass

        with (
            patch.object(self, "failed_reprofile", side_effect=PowerLoss),
            self.assertRaises(PowerLoss),
        ):
            self._skew()
        first = self._after_crash(1)
        self.assertEqual(self.calls, ["baseline", "screen_and_reprofile"])
        write = cycle.fixed._Log.put

        def stop(log, kind, value):
            if kind == "reprofile_failed":
                raise PowerLoss()
            write(log, kind, value)

        with patch.object(cycle.fixed._Log, "put", stop), self.assertRaises(PowerLoss):
            self._skew(**self._review(first))
        second = self._after_crash(2)
        done = self.invoke(max_trials=1, max_sections=0, **self._review(second))
        self.assertEqual(len(done["steps"]), 1)
        self.assertEqual(
            self.calls, ["baseline", "screen_and_reprofile", "reprofile_only", "reprofile_only"]
        )
        self.assertEqual(self.meter.assert_released()["settlements"], 5)

    def test_one_unused_approval_survives_both_sides_of_retry_journal_once(self):
        class PowerLoss(BaseException):
            pass

        args = self._review(self._skew())
        write = cycle.fixed._Log.put
        signed = []

        def stop(log, kind, value):
            if kind == "reprofile_retry":
                signed.append(deepcopy(value))
                if len(signed) == 1:
                    raise PowerLoss()
            write(log, kind, value)
            if kind == "reprofile_retry":
                raise PowerLoss()

        with patch.object(cycle.fixed._Log, "put", stop):
            for _ in range(2):
                with self.assertRaises(PowerLoss):
                    self.invoke(max_trials=1, max_sections=0, **args)
                self._restart()
                self.assertEqual(self.meter.assert_released()["settlements"], 3)
                self.assertEqual(self.calls, ["baseline", "screen_and_reprofile", "reprofile_only"])
                self.assertEqual(len(self.profiles), 2)
        self.assertEqual(len(signed), 2)
        self.assertEqual(signed[0], signed[1])
        status = self.invoke(max_trials=0, max_sections=0)
        self.assertEqual(status["action"], "interrupted")
        args["expected_sha256"] = status["screen_sha256"]
        self.assertEqual(
            self.invoke(max_trials=1, max_sections=0, expected_sha256=args["expected_sha256"]),
            status,
        )
        with self.assertRaisesRegex(ValueError, "changed pending retry approval"):
            self.invoke(max_trials=1, max_sections=0, timeout_s=2, **args)
        with patch.object(self.meter, "approve", side_effect=AssertionError("duplicate approval")):
            done = self.invoke(max_trials=1, max_sections=0, **args)
        self.assertEqual(len(done["steps"]), 1)
        self.assertEqual(self.profiles[-1].run, signed[0]["run_id"])
        self.assertEqual(self.meter.assert_released()["settlements"], 4)
        self._restart()
        self.assertEqual(self.invoke(max_trials=0, max_sections=0), done)
        self.assertEqual(self.calls, ["baseline", "screen_and_reprofile", "reprofile_only"])

    def _restore_paid_pair(self):
        self._restart()
        original = self.meter.report()
        before = self.invoke(max_trials=0, max_sections=0)
        self.assertEqual(before["action"], "interrupted")
        self.assertEqual(self.meter.report(), original)
        with (
            patch.object(self, "activate", side_effect=AssertionError("repeated activation")),
            patch.object(self, "open_profile", side_effect=AssertionError("repeated capture")),
            patch.object(self.meter, "approve", side_effect=AssertionError("repeated approval")),
        ):
            done = self.invoke(
                max_trials=1, max_sections=0, expected_sha256=before["screen_sha256"]
            )
        self.assertEqual(done["action"], "reprofile_recovered")
        self.assertEqual(len(done["steps"]), 1)
        settled = self.meter.assert_released()
        self.assertEqual(original["settled_card_ns"], settled["settled_card_ns"])
        self.assertEqual(original["settlements"], settled["settlements"])
        self._restart()
        replay = self.invoke(max_trials=0, max_sections=0, expected_sha256=done["screen_sha256"])
        self.assertEqual(replay["steps"], done["steps"])
        self.assertIn("profile_update_sha256", replay["next_request"])
        self.assertEqual(self.meter.report(), settled)

    def test_paid_pair_after_exit_requires_raw_proof_before_repairing_both_ledgers(self):
        with (
            patch.object(self, "settle_reprofile", side_effect=InterruptedError),
            self.assertRaises(InterruptedError),
        ):
            self.invoke(max_trials=1, max_sections=0)
        self._restart()
        cost = self.meter.report()
        self.assertEqual(cost["settlements"], 3)
        pin = self.invoke(max_trials=0, max_sections=0)["screen_sha256"]
        first = self.root / "studies" / "trial" / "trial-0000" / "after" / "raw"
        path = first / "rank-0" / "kernel_details.csv"
        raw = path.read_bytes()
        path.write_bytes(raw.replace(b"AllReduce", b"Broadcast"))
        with self.assertRaises(ValueError):
            self.invoke(max_trials=1, max_sections=0, expected_sha256=pin)
        self.assertEqual(self.meter.report(), cost)
        path.write_bytes(raw)
        self._restore_paid_pair()
        self.assertEqual(self.calls, ["baseline", "screen_and_reprofile"])

    def test_paid_retry_after_registration_only_restores_result(self):
        args = self._review(self._skew())
        write = cycle.fixed._Log.put

        def stop(log, kind, value):
            if kind == "result":
                raise InterruptedError()
            write(log, kind, value)

        with patch.object(cycle.fixed._Log, "put", stop), self.assertRaises(InterruptedError):
            self.invoke(max_trials=1, max_sections=0, **args)
        cost = self.meter.assert_released()
        self.assertEqual(cost["settlements"], 4)
        self._restore_paid_pair()
        self.assertEqual(self.meter.report(), cost)
        self.assertEqual(self.calls, ["baseline", "screen_and_reprofile", "reprofile_only"])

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
