"""Only diagnostic fixtures price arithmetic. No fixture can produce a public review."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_rewrite_history_fixtures as fx
import switch_ascend_review_cases as inventory
import switch_ascend_incumbent_cases as baseline

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_ascend_quote as quotes

digest = quotes.digest


class Quote(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ctx = patch.object(sys, "path", [SCRIPTS, *sys.path])
        ctx.start()
        cls.addClassCleanup(ctx.stop)
        with tempfile.TemporaryDirectory() as temp:
            cls.plan, receipts, account = fx.build(Path(temp), regression=False)
        cls.doc = dict(
            schema=quotes.large.SCHEMA,
            arms=cls.plan["arms"],
            profiles=cls.plan["preflight"]["profiles"],
            receipts=receipts,
            accounting=account,
        )

    def test_four_sections_replay_including_all_warmup_and_tail_windows(self):
        rates, obs = quotes._replay(self.plan, self.doc)
        self.assertEqual(obs["scope"], "fixture")
        self.assertEqual(set(rates), set(quotes.ARMS))
        for name, rows in rates.items():
            self.assertEqual([r["batch"] for r in rows], [1, 5, 8, 16])
            for row in rows:
                self.assertGreater(row["prefill_tps"], 0)
                self.assertGreater(row["decode_tps"], 0)
                self.assertEqual(row["draft_tps"], 0)
        account = self.doc["accounting"]
        price = deepcopy(account["price"])
        for name, rows in rates.items():
            price["arms"][name]["batches"] = rows
        cost = quotes.cost.estimate(self.plan, price)
        self.assertGreaterEqual(
            cost["total_ns"],
            sum(
                (lease["end_ns"] - lease["start_ns"]) * lease["devices"]
                for lease in account["ledger"]["leases"]
            ),
        )
        self.assertNotEqual(price, account["price"])

    def test_incumbent_replays_previous_same_model_pair_without_promoting_fixture(self):
        chosen, obs = baseline.inc._replay(self.plan, self.doc)
        self.assertEqual(chosen, baseline.inc.TREATMENT)
        self.assertEqual(obs["scope"], "fixture")
        with self.assertRaisesRegex(ValueError, "comparison originals"):
            baseline.inc._replay(self.plan, dict(self.doc, receipts=self.doc["receipts"][:1]))

    def test_no_fixture_promoted_and_no_partial_chain(self):
        with self.assertRaisesRegex(ValueError, "actual engine"):
            quotes.prepare(
                self.plan,
                self.doc,
                selection={},
                selection_sha256=digest({}),
                old_original=Path("unused-fixture"),
                catalog={},
                image={},
                archive_sha256=digest("archive"),
                hardware_sha256=digest("hardware"),
            )
        with self.assertRaisesRegex(ValueError, "four original"):
            quotes._replay(self.plan, dict(self.doc, receipts=self.doc["receipts"][:2]))

    def test_prior_pin_and_releases_cannot_be_substituted(self):
        items = list(self.doc["receipts"])
        items[-1] = dict(items[-1], prior_sha256=digest("changed"))
        with self.assertRaises(ValueError):
            quotes._replay(self.plan, dict(self.doc, receipts=items))
        account = deepcopy(self.doc["accounting"])
        del account["ledger"]["leases"][0]["release_sha256"]
        with self.assertRaises(ValueError):
            quotes._replay(self.plan, dict(self.doc, accounting=account))

    def test_mtp_and_integer_lower_bound(self):
        self.assertEqual(quotes._floor(5, 3_000_000_000), 1)
        with self.assertRaisesRegex(ValueError, "integer rate"):
            quotes._floor(1, 1_000_000_001)
        arm = self.doc["receipts"][0]["batches"][0]["rounds"][1][0]
        with self.assertRaisesRegex(ValueError, "insufficient measured"):
            quotes._fit(arm["groups"][:1], 1)
        with self.assertRaisesRegex(ValueError, "insufficient measured"):
            quotes._cell(1, [(False, arm, 1, 100)], 0)

    def test_short_groups_are_timed_at_their_own_width(self):
        batches = self.doc["receipts"][0]["batches"]
        for batch in batches:
            groups = batch["rounds"][1][0]["groups"][:2]
            opts = dict(batch=batch["batch"], mtp=0, startup_ns=25, release_ns=18)
            rate = quotes.estimate_batch(groups, **opts)
            quotes.cost._rate(rate, batch["batch"], 0)
            self.assertEqual((rate["startup_ns"], rate["release_ns"]), (25, 18))
            wall = 0
            for group in groups:
                data = quotes.timing.analyze(group)
                self.assertGreaterEqual(rate["group_ns"], data["wall_ns"] - data["active_union_ns"])
                rows = group["requests"]
                wall += rate["group_ns"] + sum(
                    quotes.cost._duration(sum(r[k] for r in rows), rate[path])
                    for k, path in (("input_tokens", "prefill_tps"), ("tokens", "decode_tps"))
                )
            elapsed = max(r["end_ns"] for r in groups[-1]["requests"]) - groups[0]["start_ns"]
            self.assertGreaterEqual(wall, elapsed)
            for bad in (dict(batch=3), dict(mtp=True), dict(startup_ns=-1), dict(release_ns=0.1)):
                with self.assertRaises(ValueError):
                    quotes.estimate_batch(groups, **dict(opts, **bad))
            with self.assertRaises(ValueError):
                quotes.estimate_batch(groups[::-1], **opts)
            with self.assertRaisesRegex(ValueError, "rank token"):
                altered = deepcopy(groups)
                altered[0]["requests"][0]["tokens"] += 1
                quotes.estimate_batch(altered, **opts)

    def test_control_hardware_and_settings_must_match(self):
        plan = deepcopy(self.plan)
        p = plan["preflight"]
        p["profiles"]["new"]["checkpoints"] = {}
        p["profiles"]["new"]["max_tokens"] = plan["max_tokens"]
        rows = {}
        for name, role in quotes.prep.ROLES.items():
            spec = plan["arms"][name]
            side = quotes.prep.SIDES[role]
            p["profiles"]["new"]["checkpoints"][side] = dict(
                manifest_sha256=digest(p["manifests"][side]),
                weights_sha256=spec["model_sha256"],
                tokenizer_bundle_sha256=spec["tokenizer_sha256"],
            )
            rows[name] = dict(runtime_sha256=spec["runtime_sha256"])
        rows["hardware_sha256"] = spec["hardware_sha256"]
        rows["candidates"] = [rows.pop("new_optimized")]
        quotes._match(plan, rows)
        with self.assertRaisesRegex(ValueError, "runtime, hardware"):
            quotes._match(plan, dict(rows, hardware_sha256=digest("foreign")))
        p["profiles"]["configs"]["old_best"]["mtp"] += 1
        with self.assertRaisesRegex(ValueError, "control settings"):
            quotes._match(plan, rows)

    def test_phase_overlap_and_no_optimistic_rounding(self):
        data = dict(
            status="complete",
            active_union_ns=7,
            phases={
                p: dict(
                    exposure_upper_ns=t,
                    prefill_tokens=inputs,
                    draft_tokens=drafts,
                    committed_tokens=1,
                )
                for p, t, inputs, drafts in (
                    ("prefill", 3, 6, 0),
                    ("decode", 4, 0, 2),
                    ("mixed", 2, 3, 1),
                )
            },
        )
        group = dict(requests=[dict(input_tokens=9, tokens=3)])
        with patch.object(quotes.timing, "analyze", return_value=data):
            rates = quotes._fit([group], 2)
            self.assertEqual(
                rates,
                dict(
                    prefill_tps=9 * 10**9 // 5, decode_tps=2 * 10**9 // 6, draft_tps=3 * 10**9 // 7
                ),
            )
            with self.assertRaisesRegex(ValueError, "unexpected draft"):
                quotes._fit([group], 0)

    def test_only_real_old_file_and_pinned_bytes(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        p = Path(temp.name) / "old"
        p.write_bytes(b"fixture-record")
        pin = sha256(p.read_bytes()).hexdigest()
        with self.assertRaises(ValueError):
            baseline.inc._read(p, pin)
        with self.assertRaisesRegex(ValueError, "different incumbent"):
            baseline.inc._read(p, digest("wrong"))
        p.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "empty incumbent"):
            baseline.inc._read(p, sha256(b"").hexdigest())

    def test_cold_reference_cannot_become_pricing_or_authorization(self):
        data = quotes.cold_start()
        self.assertEqual(data["missing_rates"], {k: [1, 5, 8, 16] for k in quotes.ARMS})
        self.assertFalse(data["device_requested"] or data["deployment_permitted"])
        self.assertNotIn("review", data)
        with self.assertRaisesRegex(ValueError, "complete original"):
            quotes.cold_start(capture={})
        with self.assertRaisesRegex(ValueError, "changed native"):
            quotes.cold_start(catalog={}, cohort={}, capture={}, expected_sha256=digest("other"))

    def test_external_selection_binds_one_treatment_and_exact_old_file(self):
        # Isolate the admission boundary from the original-receipt replay tested above.
        # Python 3.9 shares TestCase._class_cleanups across subclasses.
        # Keep the borrowed fixture's registry and sys.path restoration local.
        class FixtureReview(inventory.Review):
            _class_cleanups = []

        source = FixtureReview
        self.addCleanup(source.doClassCleanups)
        source.setUpClass()
        args = deepcopy(source.base)
        p = source.root / "incumbent"
        args["old_best_evidence_sha256"] = baseline.example(p, source.root, args)
        args["quotes"]["candidates"] = args["quotes"]["candidates"][:1]
        base = quotes.review.draft(**args)
        job = quotes.review.dispatch.prepare(
            source.root / "old",
            source.root / "new",
            args["case"],
            args["catalog"],
            review=base,
            review_sha256=digest(base),
        )
        plan = job["reserves"]["entries"][0]["plan"]
        doc = {"test": "admission only"}
        selection = dict(
            schema="switch-ascend-quote-selection/v1",
            plan_sha256=digest(plan),
            evidence_sha256=digest(doc),
            reviewer_sha256=digest("test"),
            old_best_evidence_sha256=args["old_best_evidence_sha256"],
        )
        opts = {k: args[k] for k in ("catalog", "image", "archive_sha256", "hardware_sha256")}
        opts.update(selection=selection, selection_sha256=digest(selection), old_original=p)
        rates = dict(
            new_native=base["new_native"]["batches"],
            old_best=base["old_best"]["batches"],
            new_optimized=base["candidates"][0]["batches"],
        )
        with (
            patch.object(quotes, "_replay", return_value=(rates, {})),
            patch.object(baseline.inc, "_replay", return_value=(baseline.inc.NATIVE, {})),
        ):
            report = quotes.prepare(plan, doc, **opts)
            self.assertEqual(report["review"], base)
            self.assertEqual(report["draft_sha256"], digest(base))
            self.assertFalse(report["device_requested"] or report["deployment_permitted"])
            with self.assertRaisesRegex(ValueError, "historical selection"):
                quotes.prepare(plan, {}, **opts)
            with self.assertRaisesRegex(ValueError, "runtime, hardware"):
                quotes.prepare(plan, doc, **dict(opts, hardware_sha256=digest("other")))
            p.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "incumbent evidence"):
                quotes.prepare(plan, doc, **opts)
