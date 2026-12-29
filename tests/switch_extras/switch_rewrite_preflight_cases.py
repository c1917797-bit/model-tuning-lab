"""Private, tiny generated local weights and a byte vocabulary. No external engine."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import unittest
from unittest.mock import patch
import sys
from switch_rewrite_tokenizer_cases import make_bundle, CONFIG
from switch_checkpoint_cases import weights
import json
import tempfile
from pathlib import Path

from switch_rewrite_metrics_cases import sample_plan

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import switch_checkpoint
    import switch_arch
    import switch_query_rewrite as q
    import switch_rewrite_preflight as prep
    import switch_rewrite_metrics_cases as samples
    import switch_rewrite_capture as capture
    from switch_trial import digest


def prepare_test(root):
    profiles = dict(configs={})
    arms = sample_plan()["arms"]
    for side in ("new", "old"):
        d = make_bundle(Path(root) / side)
        weights(d, vocab_size=CONFIG["vocab_size"])
        if side == "old":
            with (d / "model.safetensors").open("r+b") as f:
                f.seek(-4, 2)
                f.write(bytes([0, 0, 128, 63]))
        inv = switch_checkpoint.inventory(d)
        arch = switch_arch.inspect_config(d)
        case = profiles[side] = json.loads((ROOT / "configs/switch_joint.json").read_bytes())
        case.pop("evidence")
        case["synthetic"] = True
        case["hardware"].update(devices=1, tp_group_size=1)
        case["model"] = dict(
            name="tiny-" + side,
            architecture=arch["model_type"],
            framework="local-fixture",
            structure=arch["features"],
            **{
                k: inv[k]
                for k in (
                    "config_sha256",
                    "max_position_embeddings",
                    "parameter_count",
                    "weight_index_sha256",
                    "dtype",
                )
            },
        )
        case["baseline"].update(tp=1, max_model_len=16384, max_num_batched_tokens=16384)
        for name, role in prep.ROLES.items():
            if role == side:
                arms[name].update(
                    tokenizer_sha256=inv["tokenizer_bundle_sha256"],
                    model_sha256=inv["weights_sha256"],
                )
                profiles["configs"][name] = case["baseline"].copy()
    return arms, profiles


class Preflight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.arms, cls.profiles = prepare_test(cls.root)
        cls.base = q.plan(cls.arms, scope="cpu_diagnostic")
        cls.full = prep.prepare(
            cls.base, cls.profiles, new=cls.root / "new", old=cls.root / "old", verify_weights=True
        )

    def test_exact_tokenizer_and_local_weights_for_both_roles(self):
        plan = self.full
        q.check(json.loads(json.dumps(plan, sort_keys=True)))
        p = plan["preflight"]
        self.assertTrue(p["feasible"] and p["weights_verified"])
        self.assertFalse(p["engine_inputs_checked"] or p["deployment_permitted"])
        self.assertFalse("<|im_start|>" in json.dumps(plan))
        for name, side in prep.ROLES.items():
            tokens = p["tokens"][side]
            self.assertEqual(self.arms[name]["tokenizer_sha256"], tokens["tokenizer_bundle_sha256"])
            self.assertEqual(len(tokens["requests"]), 357)
            results = p["capacity"][name]["batches"]
            self.assertEqual([x["batch"] for x in results], [1, 5, 8, 16])
            self.assertTrue(all(b["worst_request"]["section"] == "coverage" for b in results))
            self.assertEqual([b["worst_request"]["line"] for b in results], [353] * 4)
            self.assertEqual(results[-1]["worst_request"]["required_context"], 15324 + 512)
        self.assertTrue(
            all(
                r["status"] == "keep_configuration"
                for r in prep.summary(plan)["configuration_review"].values()
            )
        )

    def test_pair_keeps_configuration_review_available(self):
        self.assertEqual(prep.inspect_pair({}, None, None, {})["status"], "needs_checkpoint_pair")
        entry = dict(checkpoints=self.full["preflight"]["manifests"])

        def replay():
            return prep.inspect_pair(entry, self.root / "old", self.root / "new", q.corpus())

        with patch.object(
            prep.tokenizer,
            "inspect",
            side_effect=[self.full["preflight"]["tokens"]["old"], ValueError("incompatible")],
        ):
            out = replay()
        self.assertEqual(out["status"], "review_tokenizer")
        self.assertEqual(out["source"]["primary"]["rows"], 320)
        self.assertEqual(out["source"]["coverage"]["rows"], 37)
        self.assertNotIn("requests", out["source"])
        self.assertEqual(out["target"], dict(status="review_tokenizer"))
        with patch.object(
            prep.tokenizer,
            "inspect",
            return_value=dict(
                self.full["preflight"]["tokens"]["new"], config_sha256=digest("wrong")
            ),
        ):
            with self.assertRaisesRegex(ValueError, "differs from inspected checkpoint"):
                replay()

    def test_native_and_optimized_can_freeze_different_chunking(self):
        p = self.full["preflight"]
        profiles = deepcopy(p["profiles"])
        profiles["configs"]["new_optimized"]["chunked_prefill"] = False
        out = prep._build(self.base, profiles, p["tokens"], p["manifests"])
        self.assertTrue(out["capacity"]["new_native"]["feasible"])
        self.assertFalse(out["capacity"]["new_optimized"]["feasible"])
        self.assertNotEqual(
            out["settings_sha256"]["new_native"], out["settings_sha256"]["new_optimized"]
        )

    def test_unsourced_one_token_claim_and_metadata_only_cannot_run(self):
        p = q.plan(self.arms, scope="fixture")
        main = samples.receipt_for(p)
        tail = samples.receipt_for(p, section="coverage")
        p["scope"] = "offline_engine"
        for rec in (main, tail):
            rec.update(scope="offline_engine", plan_sha256=digest(p))
            for arm in samples._arms(rec):
                for row in samples._requests(arm):
                    row["input_tokens"] = 1
        with self.assertRaisesRegex(ValueError, "missing tokenizer"):
            q.report(p, main, tail)
        with self.assertRaisesRegex(ValueError, "missing tokenizer"):
            q.collect(p, self.fail)
        checked = self.full["preflight"]
        prof = deepcopy(self.profiles)
        for side in prep.SIDES:
            prof[side].pop("synthetic")
        p["preflight"] = prep._build(p, prof, checked["tokens"], None)
        with self.assertRaisesRegex(ValueError, "checked weights"):
            q.collect(p, self.fail)

    def test_drift_in_tokens_arms_or_capacity_is_rejected(self):
        p = self.full["preflight"]
        for field in ("tokenizer_sha256", "model_sha256"):
            base = deepcopy(self.base)
            base["arms"]["old_best"][field] = digest("other")
            with self.assertRaises(ValueError):
                prep._build(base, p["profiles"], p["tokens"], p["manifests"])
        for drift in ("settings", "decision", "tokens", "script"):
            bad = deepcopy(self.full)
            ref = bad["preflight"]
            if drift == "settings":
                ref["profiles"]["configs"]["old_best"]["batch"] = 16
            elif drift == "decision":
                ref["engine_inputs_checked"] = True
            elif drift == "script":
                ref["scripts"]["space"] = digest("different")
            else:
                next(iter(ref["tokens"]["new"]["requests"].values()))["input_tokens"] = 1
            with self.assertRaises(ValueError):
                q.check(bad)

    def test_complete_replay_and_effective_inputs(self):
        plan = self.full
        data = plan["preflight"]

        def record(section):
            receipt = samples.receipt_for(plan, section=section)
            for arm in samples._arms(receipt):
                arm["settings_sha256"] = data["settings_sha256"][arm["name"]]
                for row in samples._requests(arm):
                    row.update(data["tokens"]["new"]["requests"][row["request_sha256"]])
            return receipt

        main = record("batches")
        tail = record("coverage")
        out = q.report(plan, main, tail)
        self.assertTrue(out["valid_outputs"])
        self.assertFalse(out["ready_for_old_best"])
        arm = next(samples._arms(tail))
        row = next(samples._requests(arm))
        for obj, key, value in [
            (row, "input_tokens", 1),
            (row, "input_ids_sha256", digest([1])),
            (arm, "settings_sha256", digest("other")),
        ]:
            old = obj[key]
            obj[key] = value
            with self.assertRaises(ValueError):
                q.verify(plan, tail, section="coverage")
            obj[key] = old

    def test_stream_checks_engine_ids_after_timing_before_next_group(self):
        from tokenizers import Tokenizer

        plan = self.full
        raw = q.corpus()
        key = next(iter(raw))
        tok = Tokenizer.from_file(str(self.root / "new" / "tokenizer.json"))
        seq = tok.encode(raw[key], add_special_tokens=False).ids

        def generate(texts, options, deadline):
            yield dict(index=0, token_id=1)
            yield dict(
                index=0,
                finish="stop",
                empty=False,
                prompt_sha256=plan["prompts"][key],
                cached_tokens=0,
                input_tokens=len(seq),
                input_ids=seq,
            )

        def run():
            return capture._group(
                generate,
                (raw[key],),
                [key],
                plan["prompts"],
                {k: plan[k] for k in capture._OPTIONS},
                10**9,
                encoding=plan["preflight"]["tokens"]["new"],
            )

        row = run()["requests"][0]
        self.assertNotIn("input_ids", row)
        self.assertEqual(row["input_ids_sha256"], digest(seq))
        seq[-1] = (seq[-1] + 1) % 256
        with self.assertRaisesRegex(ValueError, "input IDs"):
            run()
        seq.pop()
        with self.assertRaisesRegex(ValueError, "size drift"):
            run()

    def test_cli_metadata_preflight_refuses_tail_overflow_and_repairs_two_axes(self):
        profiles = deepcopy(self.profiles)
        cfg = profiles["configs"]["new_optimized"]
        cfg.update(max_model_len=15360, max_num_batched_tokens=8064)
        profiles["new"]["space"] = {"max_model_len": [16384], "max_num_batched_tokens": [16384]}
        for key, data in (("plan", self.base), ("profiles", profiles)):
            (self.root / key).write_text(json.dumps(data), encoding="utf-8")
        target = self.root / "checked.json"
        out = StringIO()
        with redirect_stdout(out):
            q.main(
                [
                    "preflight",
                    str(self.root / "plan"),
                    "--profiles",
                    str(self.root / "profiles"),
                    "--new",
                    str(self.root / "new"),
                    "--old",
                    str(self.root / "old"),
                    "--out",
                    str(target),
                ]
            )
        summary = json.loads(out.getvalue())
        self.assertFalse(summary["feasible"] or summary["weights_verified"])
        trial = summary["configuration_review"]["new_optimized"]
        self.assertEqual(
            trial["changes"], {"max_model_len": 16384, "max_num_batched_tokens": 16384}
        )
        bad = json.loads(target.read_bytes())
        with self.assertRaisesRegex(ValueError, "inadmissible fixed batch"):
            q.collect(bad, self.fail)
