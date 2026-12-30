"""Protocol, binding, replay and release tests. No inference and no service required."""

import hashlib
import io
from contextlib import redirect_stdout
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), str(Path(__file__).parent), *sys.path]):
    import switch_concurrent_host as host
    import switch_concurrent_client_cases as wire
    import switch_rewrite_concurrent as online
    from switch_rewrite_cost_cases import synthetic_plan
    import switch_query_rewrite as qr
    import switch_large_evidence as evidence
    import switch_large_feedback as feedback
    import switch_large_pair as pair
    import switch_rewrite_preflight as prep
    from switch_trial import digest


def fixture():
    seed = synthetic_plan()
    base = qr.plan(seed["arms"], scope="fixture", max_tokens=16)
    p = seed["preflight"]
    for side, t in p["tokens"].items():
        t["request_order_sha256"] = digest(list(base["prompts"]))
        t["requests"] = {
            key: dict(input_tokens=100, prompt_sha256=pin, input_ids_sha256=digest([side, pin]))
            for key, pin in base["prompts"].items()
        }
    base["preflight"] = prep._build(base, p["profiles"], p["tokens"], None)
    prep.check(base, execution=True)
    return base


def alias(name):
    return digest(["test-card", name])


def approved(plan):
    return online.review(
        plan, {n: alias(n) for n in plan["arms"]}, session_s=30, cleanup_s=5, timeout_s=2
    )


class Service:
    def __init__(self, plan, name, sid, hard, fault=None):
        self.plan, self.name, self.sid = plan, name, sid
        self.hard, self.fault = hard, fault
        self.release_count = self.sent = 0

    def start(self):
        spec = self.plan["arms"][self.name]
        layout = self.plan["preflight"]
        self.live = dict(
            arm=spec,
            config=layout["profiles"]["configs"][self.name],
            chunked_prefill=True,
            sample_sha256=self.sid,
            measurement_purpose="benchmark",
            prefix_cache=False,
            profiling=False,
            apply_chat_template=False,
            add_special_tokens=False,
            released=False,
            quiescent=True,
            ranks=[
                dict(
                    rank=i,
                    replica=0,
                    stage=0,
                    lane=i,
                    before_sha256=digest(["before", i]),
                    activation_sha256=digest([self.sid, "on", i]),
                    sample_sha256=self.sid,
                    arm_sha256=digest(spec),
                    settings_sha256=layout["settings_sha256"][self.name],
                    quiescent=True,
                )
                for i in range(spec["devices"])
            ],
        )
        self.live["activation_sha256"] = digest(self.live)
        return self.live

    def state(self):
        if self.fault == "profile" and self.sent:
            return dict(self.live, profiling=True)
        return self.live

    def identity(self, *, deadline_ns):
        assert time.perf_counter_ns() < deadline_ns < self.hard
        return alias("other" if self.fault == "alias" else self.name)

    def send(self, prompt, *, max_tokens, deadline_ns, stop):
        self.sent += 1
        assert (
            time.perf_counter_ns() < deadline_ns < self.hard
            and max_tokens == 16
            and not stop.is_set()
        )
        if self.fault == "timeout":
            raise TimeoutError(prompt)
        pin = hashlib.sha256(prompt.encode()).hexdigest()
        side = "old" if self.name == online.INCUMBENT else "new"
        ids = digest([side, pin]) if self.fault != "input" else digest("bad")
        first = time.perf_counter_ns()
        return dict(
            input_tokens=100,
            input_ids_sha256=ids,
            tokens=2,
            answer_sha256=digest(["answer", side, pin]),
            first_ns=first,
            last_ns=time.perf_counter_ns(),
            finish="stop",
            cached_tokens=None,
            stream_sha256=digest([self.sid, self.sent]),
        )

    def release(self):
        self.release_count += 1
        return dict(
            sample_sha256=self.sid,
            activation_sha256=self.live["activation_sha256"],
            released=True,
            quiescent=True,
            ranks=[
                dict(
                    rank=i,
                    activation_sha256=digest([self.sid, "on", i]),
                    released=True,
                    after_sha256=digest(["before", i]),
                    peak_bytes=1024 + i,
                    release_sha256=digest([self.sid, "off", i]),
                )
                for i in range(3 if self.fault == "leak" else 4)
            ],
        )


def observation(matrix, *, regress=False, issued=None):
    """Deterministic token timestamps for reducer and private CPU journal tests."""
    job = matrix.next_job()
    name, width = job["arm"], job["concurrency"]
    plan = matrix.plan
    arm = plan["arms"][name]
    pos = len(matrix.charges)
    pin = digest(issued if issued is not None else ["illustration", pos])
    sid = online.sample_id(digest(arm), "benchmark", pin)
    service = Service(plan, name, sid, None)
    start = issued["start_ns"] if issued is not None else matrix.last + 1
    step = 2000 if (name == online.CANDIDATE) == regress else 1000
    if issued is not None:
        step //= 100
    side = prep.ROLES[name]
    refs = plan["preflight"]["tokens"][side]["requests"]

    def rows(keys, offset):
        for i, k in enumerate(keys):
            begin = offset + i // width * 4 * step
            yield dict(
                refs[k],
                request_sha256=k,
                start_ns=begin,
                first_ns=begin + step,
                last_ns=begin + 2 * step,
                end_ns=begin + 3 * step,
                tokens=3,
                answer_sha256=digest([side, plan["prompts"][k]]),
                finish="stop",
                cached_tokens=0,
                stream_sha256=digest([sid, offset, k]),
            )

    entry = dict(
        job=job,
        deadline_ns=start + 25 * online.S,
        failure=None,
        alias=alias(name),
        start=service.start(),
        release=service.release(),
        warmups=[list(rows(matrix.keys[:width], start + 1))],
        rows=list(rows(matrix.keys, start + 10000)),
    )
    lease = dict(
        lease_sha256=pin,
        start_ns=start,
        end_ns=start + 5_000_000,
        hardware_sha256=arm["hardware_sha256"],
        devices=4,
    )
    return entry, lease


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = fixture()
        cls.rule = approved(cls.plan)

    def matrix(self):
        return online.Matrix(self.plan, self.rule)

    def test_schedule_and_full_synthetic_replay(self):
        self.assertEqual(
            (self.rule["sessions"], self.rule["measured_requests"], self.rule["warmup_requests"]),
            (48, 17136, 360),
        )
        m = self.matrix()
        self.assertEqual(
            [x["arm"] for x in m.jobs[:4]],
            [online.CONTROL, online.CANDIDATE, online.CANDIDATE, online.CONTROL],
        )
        while m.next_job():
            m.add(*observation(m))
        result = m.report()
        self.assertEqual(result["sessions"], 48)
        self.assertEqual(len(result["comparisons"]), 8)
        self.assertFalse(
            any(
                result[k]
                for k in (
                    "online_passed",
                    "fixed_batch_evidence",
                    "quality_evidence",
                    "timing_measured",
                )
            )
        )
        self.assertIsNone(result["failure"])
        for i, panel in enumerate(result["comparisons"]):
            self.assertEqual(panel["concurrency"], (1, 5, 8, 16)[i % 4])
            comp = panel["comparison"]
            self.assertTrue(comp["passed"])
            self.assertEqual(comp["same_tokenizer"], i < 4)
            self.assertEqual(comp["requests_per_round"], 357)
            self.assertEqual(comp["pooled"]["tokens_per_s"] is None, i >= 4)
        json.dumps(result, allow_nan=False)

    def test_failed_front_blocks_incumbent(self):
        m = self.matrix()
        while m.next_job():
            m.add(*observation(m, regress=True))
        self.assertEqual(len(m.charges), 24)
        self.assertEqual(m.failure, "comparison_failed")
        self.assertNotIn(online.INCUMBENT, [r["arm"] for r in m.charges])

    def test_same_input_repetition_cannot_hide_drift(self):
        m = self.matrix()
        m.add(*observation(m))
        entry, lease = observation(m)
        entry["rows"][-1]["answer_sha256"] = digest("different")
        m.add(entry, lease)
        self.assertEqual(m.failure, "output_drift")
        self.assertIsNone(m.next_job())

    def test_deadline_crossed_after_release_is_accounted(self):
        m = self.matrix()
        entry, lease = observation(m)
        proof = digest(entry)
        lease["end_ns"] = lease["start_ns"] + 30 * online.S + 1
        m.add(entry, lease)
        self.assertEqual(digest(entry), proof)
        self.assertEqual(m.failure, "overrun")
        self.assertEqual(m.report()["settled_card_ns"], (30 * online.S + 1) * 4)
        self.assertIsNone(m.next_job())

    def test_physical_order_lease_and_preflight(self):
        for fault in (
            "physical",
            "input",
            "order",
            "deadline",
            "rank",
            "activation",
            "warmup",
            "missing",
        ):
            with self.subTest(fault=fault):
                m = self.matrix()
                entry, lease = observation(m)
                if fault == "physical":
                    rows = entry["rows"]
                    j = next(
                        i
                        for i, row in enumerate(rows)
                        if row["prompt_sha256"] in {v["prompt_sha256"] for v in rows[:i]}
                    )
                    k = next(
                        i
                        for i, row in enumerate(rows)
                        if row["prompt_sha256"] == rows[j]["prompt_sha256"]
                    )
                    rows[k]["request_sha256"], rows[j]["request_sha256"] = (
                        rows[j]["request_sha256"],
                        rows[k]["request_sha256"],
                    )
                elif fault == "input":
                    entry["rows"][-1]["input_ids_sha256"] = digest("retokenized")
                elif fault == "order":
                    entry["job"]["control"] = online.INCUMBENT
                elif fault == "deadline":
                    lease["end_ns"] = entry["rows"][-1]["end_ns"] - 1
                elif fault == "rank":
                    entry["release"]["ranks"].pop()
                elif fault == "activation":
                    entry["start"]["profiling"] = True
                elif fault == "warmup":
                    entry["warmups"] = []
                else:
                    entry["rows"].pop()
                with self.assertRaises(ValueError):
                    m.add(entry, lease)
                self.assertIsNone(m.next_job())

    def test_cannot_relabel_fixture_or_change_scope(self):
        with self.assertRaises(ValueError):
            online.Matrix(self.plan, dict(self.rule, scope="ascend"))
        with self.assertRaises(ValueError):
            approved(dict(self.plan, scope="offline_engine"))
        with self.assertRaises(ValueError):
            approved(dict(self.plan, prefix_cache=True))


class Reserved(unittest.TestCase):
    def setUp(self):
        self.plan = fixture()
        p = self.plan.pop("preflight")
        self.options = dict(
            aliases={n: alias(n) for n in self.plan["arms"]}, session_s=30, cleanup_s=5, timeout_s=2
        )
        p["profiles"]["new"]["concurrent_validation"] = self.options
        self.plan["preflight"] = prep._build(self.plan, p["profiles"], p["tokens"], None)

    def test_command_matches_independent_review_and_refuses_drift(self):
        expected = dict(
            concurrent_review_sha256=digest(approved(self.plan)),
            concurrent_reserve_ns=48 * 4 * 30 * online.S,
        )
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "plan.json"
            path.write_text(json.dumps(self.plan), encoding="utf-8")
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(online.main(["reserve", str(path)]), 0)
            self.assertEqual(json.loads(out.getvalue()), expected)
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(online.main(["extract", str(path)]), 0)
            self.assertEqual(
                digest(json.loads(out.getvalue())), expected["concurrent_review_sha256"]
            )
        aliases = dict(self.options["aliases"], new_native=digest("other"))
        for edit in (
            dict(session_s=31),
            dict(timeout_s=3),
            dict(cleanup_s=4),
            dict(aliases=aliases),
        ):
            with self.subTest(edit=edit), self.assertRaisesRegex(ValueError, "changed reserved"):
                online.review(self.plan, **dict(self.options, **edit))
        self.assertEqual(online.commitment(fixture()), {})
        profile = self.plan["preflight"]["profiles"]["new"]
        for bad in (None, {}, dict(self.options, online_passed=True)):
            profile["concurrent_validation"] = bad
            with self.assertRaises(ValueError):
                online.commitment(self.plan)

    def test_reconcile_generation_ids_for_each_real_arm_and_tokenizer(self):
        stops = {"old": [2, 1], "new": [5, 4]}
        arms = {}
        tokens = {}
        for name, role in prep.ROLES.items():
            spec = dict(stop_ids=stops[role], generation_config_sha256=digest(role))
            tokens[role] = dict(vocab_size=7, stop_contract=spec)
            arms[name] = dict(stop_contract=deepcopy(spec))
        manifests = {
            side: dict(tokenizer_files={"generation_config.json": digest(role)})
            for role, side in prep.SIDES.items()
        }
        plan = dict(
            scope="offline_engine", arms=arms, preflight=dict(tokens=tokens, manifests=manifests)
        )
        self.assertEqual(online._stops(plan, None), stops)
        rule = dict(scope="ascend", stop_ids=online._stops(plan, stops))
        for name, role in prep.ROLES.items():
            self.assertEqual(online._arm_stops(rule, name), stops[role])
        for wrong in ([4], [4, 5], [2, 1], None, []):
            with self.assertRaises(ValueError):
                online._stops(plan, dict(stops, new=wrong))
        arms["new_optimized"]["stop_contract"] = dict(stop_ids=[4])
        with self.assertRaises(ValueError):
            online._stops(plan, stops)
        for data in [*arms.values(), *tokens.values()]:
            del data["stop_contract"]
        with self.assertRaises(ValueError):
            online._stops(plan, stops)
        for role, token in tokens.items():
            token["generation_stops"] = dict(
                stop_ids=stops[role], generation_config_sha256=digest(role)
            )
        self.assertEqual(online._stops(plan, stops), stops)
        self.assertEqual(online._stops(plan, None), stops)
        for wrong in (
            dict(new=[4]),
            dict(stops, new=[7]),
            dict(stops, old=[True, 2]),
            dict(stops, new=[4, 4]),
        ):
            with self.assertRaises(ValueError):
                online._stops(plan, wrong)
        tokens["new"]["generation_stops"]["generation_config_sha256"] = digest("different")
        with self.assertRaises(ValueError):
            online._stops(plan, stops)

    def test_independent_assessment_cannot_add_a_saved_quality_verdict(self):
        entry = dict(action="profile_and_tune", identity_scope="pinned_files", checkpoints={})
        with (
            patch.object(evidence, "_plan", return_value=self.plan),
            patch.object(evidence.quality, "freeze", side_effect=AssertionError),
        ):
            for name in ("quality", "freeze_quality"):
                doc = {"arms": self.plan["arms"], name: dict(paths={}, passed=True)}
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "need_concurrent"):
                    evidence.evaluate(doc, {}, {}, entry, {}, self.plan["preflight"]["tokens"])

    def test_pending_never_enters_positive_history_and_negative_survives(self):
        data = dict(
            plan=self.plan,
            performance=dict(
                observation=dict(task_sha256=digest("fixed")),
                passed=True,
                veto=False,
                status="passed",
                checks=[],
                reasons=[],
            ),
            quality=dict(passed=True, veto=False, status="passed"),
        )
        action = pair._action(
            dict(manifests={"target": {}}),
            {},
            dict(status="encoded"),
            dict(identity_scope="pinned_files", action="profile_and_tune"),
            data,
        )
        self.assertEqual(action, "need_concurrent")
        facts = dict(
            data,
            action="review_engine_candidate",
            context=dict(pair="fixture"),
            ranking=None,
            search=dict(candidates=[]),
        )
        with tempfile.TemporaryDirectory() as folder:
            first = feedback.ledger(Path(folder), facts, None)
            decision = first["record"]["decision"]
            self.assertEqual(decision["action"], "need_concurrent")
            self.assertFalse(decision["feedback"]["review_candidate"])
            self.assertEqual(first, feedback.ledger(Path(folder), facts, first["sha256"]))
            facts.update(
                action="performance_veto",
                performance=dict(data["performance"], veto=True, passed=False, status="regression"),
            )
            next_decision = feedback.ledger(Path(folder), facts, None)["record"]["decision"]
            self.assertEqual(next_decision["previous_positive_configs"], [])
            self.assertEqual(
                next_decision["withheld_configs"], [decision["feedback"]["config_sha256"]]
            )


class Leases(unittest.TestCase):
    def setUp(self):
        self.plan = fixture()
        self.rule = approved(self.plan)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.root.chmod(0o700)
        self.grant = dict(
            schema="switch-ascend-grant/v1",
            allocation_sha256=digest("unit allocation"),
            hardware_sha256=self.plan["arms"][online.CONTROL]["hardware_sha256"],
            review_sha256=digest(self.rule),
            resources=list(range(4)),
            limit_ns=300 * online.S,
            expires_unix_ns=time.time_ns() + 300 * online.S,
            scope="cpu_test",
        )
        self.handles = []
        self.fault = None

    def factory(self, name, sid, hard):
        h = Service(self.plan, name, sid, hard, self.fault)
        self.handles.append(h)
        return h

    def resume(self, allow=True, sessions=1):
        m = host.Meter(self.root, grant=self.grant, grant_sha256=digest(self.grant))
        return host.run(
            self.plan,
            self.rule,
            m,
            factory=self.factory,
            approve=lambda pin, job: allow,
            sessions=sessions,
        )

    def replay(self, result):
        return host.replay(
            self.plan,
            self.rule,
            self.grant,
            digest(self.grant),
            self.root,
            head_sha256=result["head_sha256"],
        )

    def test_resume_replay_and_tamper(self):
        with patch.object(host.client, "request", side_effect=AssertionError):
            first = self.resume()
            self.assertEqual(self.replay(first), first)
            second = self.resume()
            self.assertEqual(self.replay(second), second)
            self.assertEqual(second["sessions"], 2)
            self.assertGreater(second["settled_card_ns"], first["settled_card_ns"])
            self.assertEqual([h.sent for h in self.handles], [358, 358])
            self.assertEqual([h.release_count for h in self.handles], [1, 1])
            self.assertFalse(second["timing_measured"])
        with self.assertRaises(ValueError):
            self.replay(first)
        early = self.root / self.grant["allocation_sha256"] / "00000000.json"
        original = early.read_bytes()
        early.write_text(json.dumps(dict(json.loads(original), previous=digest("forged"))))
        with self.assertRaises(ValueError):
            self.replay(second)
        early.write_bytes(original)
        path = host._records(self.root, self.grant) / "00000000.json"
        raw = path.read_text()
        self.assertNotIn("im_start", raw)
        wrong = json.loads(raw)
        wrong["rows"][0]["tokens"] += 1
        path.write_text(json.dumps(wrong))
        with self.assertRaises(ValueError):
            self.resume()
        self.assertEqual(len(self.handles), 2)

    def test_http_frames_to_private_replay(self):
        # Drive all corpus rows through the HTTP parser. The only transport is BytesIO.
        def ids(pin):
            return list(pin.encode("ascii")) + [12] * 36

        p = self.plan.pop("preflight")
        for ref in p["tokens"]["new"]["requests"].values():
            ref["input_ids_sha256"] = digest(ids(ref["prompt_sha256"]))
        self.plan["preflight"] = prep._build(self.plan, p["profiles"], p["tokens"], None)
        card = dict(id=wire.MODEL, root=None, parent=None, max_model_len=9216)
        with self.assertRaises(ValueError):
            online.Matrix(self.plan, self.rule)
        self.rule = approved(self.plan)
        self.rule["aliases"][online.CONTROL] = digest(card)
        self.grant["review_sha256"] = digest(self.rule)
        prompts = list(online.corpus().values())
        expected = iter([None, prompts[0], None, *prompts, None])
        sent = []

        def connect(*args, **kwargs):
            text = next(expected)
            if text is None:
                return wire.Socket(
                    [json.dumps(dict(data=[card])).encode()], mime="application/json"
                )
            a, b, u = wire.events()
            a["choices"][0]["prompt_token_ids"] = ids(hashlib.sha256(text.encode()).hexdigest())
            u["usage"].update(prompt_tokens=100, total_tokens=102)
            sock = wire.Socket(wire.frames([a, b, u]))
            sent.append(sock.sent)
            return sock

        def send(service, text, **kw):
            return host.client.request(wire.ADDRESS, wire.MODEL, text, **kw)

        def identify(service, **kw):
            return host.client.identity(wire.ADDRESS, wire.MODEL, **kw)

        with (
            patch.object(wire.socket, "create_connection", connect),
            patch.object(Service, "send", send),
            patch.object(Service, "identity", identify),
        ):
            result = self.resume()
        self.assertIsNone(result["failure"])
        self.assertEqual(self.replay(result), result)
        self.assertEqual(
            [json.loads(data.split(b"\r\n\r\n")[1])["prompt"] for data in sent],
            [prompts[0], *prompts],
        )

    def test_release_cannot_reuse_activation(self):
        release = Service.release

        def stale(handle):
            end = release(handle)
            end["ranks"][0]["release_sha256"] = handle.live["activation_sha256"]
            return end

        with patch.object(Service, "release", stale), self.assertRaises(ValueError):
            self.resume()
        self.assertEqual(len(list(self.root.glob("*.busy"))), 5)

    def test_denial_or_underfunding_cannot_activate(self):
        for allow in (False, True):
            if allow:
                self.grant["limit_ns"] = 30 * online.S * 4 - 1
            with self.assertRaises(ValueError):
                self.resume(allow)
        self.assertFalse(self.handles)
        self.assertFalse(list(self.root.glob("*.busy")))

    def test_timeout_charged_once(self):
        self.fault = "timeout"
        result = self.resume(sessions=48)
        self.assertEqual(result["failure"], "timeout")
        self.assertGreater(result["settled_card_ns"], 0)
        self.assertEqual(self.resume(), result)
        self.assertEqual(self.replay(result), result)
        self.assertEqual(len(self.handles), 1)
        self.assertEqual(self.handles[0].release_count, 1)
        self.assertFalse(list(self.root.glob("*.busy")))

    def test_wrong_input_stops_after_warmup(self):
        self.fault = "input"
        result = self.resume()
        self.assertEqual(result["failure"], "input_drift")
        self.assertEqual(result["diagnostic"]["phase"], "warmup")
        self.assertEqual(self.handles[0].sent, 1)

    def test_bad_third_measured_input_stops_at_four_calls_including_warmup(self):
        send = Service.send

        def faulty(service, text, **kw):
            reply = send(service, text, **kw)
            if service.sent == 4:
                reply["input_ids_sha256"] = digest("different-input")
            return reply

        with patch.object(Service, "send", faulty):
            result = self.resume(sessions=48)
        self.assertEqual(
            result["diagnostic"],
            dict(
                reason="input_drift",
                phase="measurement",
                request_sha256=list(online.corpus())[2],
                started=3,
                completed=2,
            ),
        )
        self.assertEqual(self.handles[0].sent, 4)
        self.assertEqual(self.handles[0].release_count, 1)
        self.assertEqual(self.replay(result), result)
        self.assertEqual(self.resume(), result)
        self.assertEqual(len(self.handles), 1)

    def test_answer_drift_after_resume_stops_before_new_timing(self):
        self.resume()
        send = Service.send

        def faulty(service, text, **kw):
            return dict(send(service, text, **kw), answer_sha256=digest("new-result"))

        with patch.object(Service, "send", faulty):
            result = self.resume(sessions=48)
        self.assertEqual(result["failure"], "output_drift")
        self.assertEqual(result["diagnostic"]["phase"], "warmup")
        self.assertEqual(self.handles[1].sent, 1)
        self.assertEqual(self.replay(result), result)

    def test_alias_or_profiling_drift(self):
        self.fault = "profile"
        self.assertEqual(self.resume()["failure"], "capture")
        self.assertEqual(self.handles[0].sent, 1)

    def test_unexpected_service_before_first_prompt(self):
        self.fault = "alias"
        self.assertEqual(self.resume()["failure"], "capture")
        self.assertEqual(self.handles[0].sent, 0)

    def test_leak_quarantines_all_cards(self):
        self.fault = "leak"
        with self.assertRaises(ValueError):
            self.resume()
        self.assertEqual(len(list(self.root.glob("*.busy"))), 5)
        with self.assertRaises(ValueError):
            self.resume()
        self.assertEqual(len(self.handles), 1)
