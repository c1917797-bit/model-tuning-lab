"""Verify explicit prefill modes across synthetic, local screen and failure callbacks."""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

import switch_joint_cases as fixture
from switch_joint_cases import digest, evidence, switch_space

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_reprofile_incident as incidents
    import switch_screen_usage as usage
    import switch_traffic as traffic


class ChunkActivation(unittest.TestCase):
    def setUp(self):
        self.f = fixture.Decisions()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        case = self.f.case
        case["price"] = dict(prefill_tps=1000, decode_tps=250, setup_s=1, card_seconds=700)
        case["space"] = {k: [v] for k, v in case["baseline"].items()}
        case["space"]["graph"] = [0, 1]

    def request(self, mode):
        f = self.f
        f.case["chunked_prefill"] = mode
        f.policy["case_sha256"] = digest(f.case)
        f.space = switch_space.enumerate_space(f.case)
        req = f.plan()["decision"]["request"]
        self.assertIs(req.get("chunked_prefill"), mode)
        self.assertEqual(req["control"], f.case["baseline"])
        self.assertEqual(req["treatment"], dict(f.case["baseline"], graph=1))
        self.assertNotIn("chunked_prefill", req["control"])
        self.assertEqual(req["candidate"], digest(req["treatment"]))
        return req

    def stream(self, i, key, sid, deadline, stop):
        yield dict(token_id=1)
        time.sleep(0.001)
        yield dict(token_id=2)
        yield dict(
            id=key,
            sample_id=sid,
            finish="stop",
            input_tokens=self.f.case["workloads"][i]["input_tokens"],
            prompt_sha256=self.f.ref[i][key]["prompt_sha256"],
        )

    def collect(self, req, released, *, omit=False):
        f = self.f

        @contextmanager
        def activate(arm, cfg, sid):
            knobs = req["control" if arm == "control" else "treatment"]
            self.assertEqual(cfg, dict(knobs, chunked_prefill=req["chunked_prefill"]))
            self.assertIs(cfg["chunked_prefill"], req["chunked_prefill"])
            if omit:
                del cfg["chunked_prefill"]
            proof = dict(
                activation=cfg,
                sample_id=sid,
                runtime_sha256=f.policy["runtime_sha256"],
                rank_proofs={str(k): digest([sid, k]) for k in range(4)},
            )
            try:
                yield proof
            finally:
                proof.update(released=True)
                released.append(arm)

        return evidence.collect(
            f.case, f.policy, req, f.ref, activate, self.stream, profile=f.profile, root=f.root
        )

    def test_explicit_mode_survives_collection_usage_and_incident_replay(self):
        f = self.f
        candidates, activations = set(), set()
        for mode in (False, True):
            with self.subTest(mode=mode):
                req = self.request(mode)
                before, released = deepcopy(req), []
                raw = self.collect(req, released)
                self.assertEqual(req, before)
                for label in ("control", req["candidate"]):
                    self.assertEqual(released.count(label), 8)
                row = evidence.verify(f.case, f.policy, req, raw, set())
                pin = digest(dict(req["treatment"], chunked_prefill=mode))
                self.assertEqual(row["profile_treatment_sha256"], pin)
                candidates.add(req["candidate"])
                activations.add(pin)
                cost = traffic.cost(f.case, req["treatment"], f.policy["repeats"])
                audit = usage.assess(f.case, req, raw, cost)
                self.assertEqual(audit["by_arm"]["treatment"]["activations"], 8)
                event = incidents.build(
                    req, raw, "local_1", "decode", "activation", "RuntimeError", True
                )
                self.assertEqual(event["treatment_sha256"], pin)
                incidents.verify(event, digest(req), raw)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(len(activations), 2)

    def test_missing_mode_at_activation_stops_before_stream_and_releases(self):
        req, released = self.request(False), []
        with patch.object(self, "stream", side_effect=AssertionError("unexpected stream")):
            with self.assertRaisesRegex(ValueError, "activation"):
                self.collect(req, released, omit=True)
        self.assertEqual(released, ["control"])

    def test_resealed_request_and_each_arm_must_match_the_mode(self):
        f = self.f
        for mode in (False, True):
            req = self.request(mode)
            raw = f.simulate(req)
            for cell in raw["cells"]:
                for pair in cell["pairs"]:
                    for arm in pair:
                        arm["activation"] = dict(arm["activation"], chunked_prefill=mode)
            evidence.verify(f.case, f.policy, req, raw, set())
            for bad in (None, not mode, int(mode)):
                for index in (None, 0, 1):
                    with self.subTest(mode=mode, bad=bad, index=index):
                        request, receipt = deepcopy((req, raw))
                        target = (
                            request
                            if index is None
                            else receipt["cells"][0]["pairs"][0][index]["activation"]
                        )
                        if bad is None:
                            del target["chunked_prefill"]
                        else:
                            target["chunked_prefill"] = bad
                        receipt["request_sha256"] = digest(request)
                        with self.assertRaises(ValueError):
                            evidence.verify(f.case, f.policy, request, receipt, set())
                        with self.assertRaises(ValueError):
                            incidents.build(
                                request,
                                receipt,
                                "local_2",
                                "decode",
                                "activation",
                                "RuntimeError",
                                True,
                            )
                        if index is not None:
                            with self.assertRaises(ValueError):
                                usage.assess(f.case, request, receipt, 1)
