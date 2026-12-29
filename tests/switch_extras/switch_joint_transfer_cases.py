"""In-memory examples exercise admission in a disposable, isolated review ledger."""

from copy import deepcopy
from datetime import date
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_joint_evidence as evidence
    import switch_memory as memory
    from switch_joint_transfer import priors
    from switch_record import write_new
    from switch_trial import digest
finally:
    sys.path.pop(0)


class Clock(date):
    @classmethod
    def today(cls):
        return cls(2026, 12, 30)


class TransferTests(unittest.TestCase):
    def setUp(self):
        clock = patch.object(memory, "date", Clock)
        clock.start()
        self.addCleanup(clock.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / ".agents/experiments"
        self.dest.mkdir(parents=True)
        (self.dest.parent / "skills.registry.yaml").write_text(
            "skills: [{id: skill, status: stable}]"
        )
        self.ledger = self.root / memory.lesson_review.LEDGER
        self.ledger.write_text("{}")
        self.case = json.loads((ROOT / "configs/switch_joint.json").read_text(encoding="utf-8"))
        self.cfg = dict(self.case["baseline"], tp=2, dp=2)
        self.profile = dict(synthetic=False, dominant="communication", evidence_sha256=digest("p"))
        self.policy = dict(
            scope="service",
            same_device_count=True,
            budget=4,
            repeats=3,
            output_mode="exact",
            ttft_ratio=1.0,
            tpot_ratio=1.0,
            throughput_ratio=1.0,
            noise=0.1,
            cost=0.01,
            references=[digest(w) for w in self.case["workloads"]],
            runtime_sha256=digest("r"),
            attestation_sha256=digest("attest"),
            profile_sha256=digest("p"),
            allow_transfer=True,
        )

    def insert(self, day=1, *, rejected=False, same_name=False, pending=False):
        key = f"exp-202611{day:02d}-transfer"
        case = deepcopy(self.case)
        if not same_name:
            case["model"]["name"] = "Source"
        case["model"].update(
            weight_index_sha256=digest("old weights"), config_sha256=digest("old config")
        )
        policy = dict(self.policy, case_sha256=digest(case))
        arm = dict(ttft_ms=1, tpot_ms=1, throughput_tps=100)
        cells = [
            dict(
                workload=w,
                control=arm,
                treatment=dict(arm, throughput_tps=150),
                gain=0.5,
                margins=[0.0, 0.0, 0.5],
            )
            for w in case["workloads"]
        ]
        req = dict(candidate=digest(self.cfg), treatment=self.cfg)
        row = dict(
            evidence=digest(key),
            candidate=digest(self.cfg),
            gain=0.5,
            cells=cells,
            hard_failures=["quality"] if rejected else [],
            screening_pass=not rejected,
        )
        entry = evidence.proposal(case, policy, self.profile, req, row)
        if not rejected:
            entry["decision"] = "accepted"
        write_new(entry, key, self.dest)
        ledger = json.loads(self.ledger.read_text())
        ledger[key] = dict(
            sha256=memory.lessons.digest(self.dest / (key + ".yaml")),
            state="pending" if pending else "adopted",
            skills=["skill"],
            reason="test only",
            review_by="2027-01-01",
            reviewed_on="2026-11-15",
        )
        self.ledger.write_text(json.dumps(ledger))
        return key

    def hints(self, **kw):
        self.policy["case_sha256"] = digest(self.case)
        return priors(self.root, self.case, self.policy, self.profile, [self.cfg], **kw)

    def test_opt_in_and_review_cutoff(self):
        self.assertEqual(self.hints(), {})
        key = self.insert()
        self.insert(2, pending=True)
        self.assertEqual(self.hints(before="2026-11-15"), {})
        item = self.hints(before="2026-11-16")[digest(self.cfg)]
        self.assertEqual(item["ids"], [key])
        self.assertGreater(item["net_lower"], 0)
        self.assertEqual(item["features"]["topology"], [2, 2, 1])
        self.policy["allow_transfer"] = False
        self.assertEqual(self.hints(), {})

    def test_rejected_quality_vetoes_positive_transfer(self):
        self.insert()
        self.assertTrue(self.hints())
        self.insert(2, rejected=True)
        self.assertEqual(self.hints(), {})

    def test_same_model_different_weights(self):
        self.insert(same_name=True)
        self.assertEqual(self.hints(), {})

    def test_incompatible_contexts(self):
        self.insert()
        for obj, key, new in [
            (self.case["hardware"], "hbm_gib", 32),
            (self.case["model"], "dtype", "FP16"),
            (self.case["model"]["structure"], "head_dim", 128),
            (self.case["workloads"][0], "input_tokens", 128),
            (self.cfg, "graph", 1),
            (self.policy, "output_mode", "natural"),
        ]:
            old = obj[key]
            obj[key] = new
            with self.subTest(key=key):
                self.assertEqual(self.hints(), {})
            obj[key] = old
        self.case["traffic"] = {"rate": 12}
        with self.assertRaisesRegex(ValueError, "traffic"):
            self.hints()


if __name__ == "__main__":
    unittest.main()
