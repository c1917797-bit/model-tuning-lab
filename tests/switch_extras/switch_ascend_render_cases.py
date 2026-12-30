"""Fixture-only paired template collection. No model, benchmark corpus or engine import."""

from contextlib import contextmanager
from copy import deepcopy
import unittest

import switch_cycle_quality_cases as fx

cycle, digest = fx.cycle, fx.digest
pin = cycle.quality.text_pin
DATASETS = ("longbenchv2", "humaneval")


class Rendering(fx.Sync):
    """Two reversible byte vocabularies with different IDs for the same text."""

    def __init__(self, old, fault):
        super().__init__(fault)
        self.offset = 256 if old else 0
        self.decoded_inputs = []

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return [v + self.offset for v in text.encode()]

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces=None):
        if skip_special_tokens:
            assert clean_up_tokenization_spaces is None
            return bytes(ids).decode()
        assert clean_up_tokenization_spaces is False
        text = bytes(v - self.offset for v in ids).decode()
        self.decoded_inputs.append(text)
        return text.strip() if self.fault == "lossy" else text

    def apply_chat_template(self, messages, **options):
        rendered = super().apply_chat_template(messages, **options)
        if self.fault == "alter":
            rendered = rendered.replace("问", "題")
        return rendered


class RenderCases(unittest.TestCase):
    def setUp(self):
        self.audit, self.bindings, self.engines = {}, {}, {}
        self.obs = dict(proofs=[], receipts=[], groups=[], released_ns=0, clock_sha256=digest(1))
        self.owner = fx.Fixture(self.obs)
        arms = {
            n: dict(devices=1, tokenizer_sha256=digest(cycle.prep.ROLES[n]))
            for n in cycle.large.ARMS
        }
        cfg = dict(mtp=0)
        tokens = dict(vocab_size=512, max_position_embeddings=4096)
        self.plan = dict(
            arms=arms,
            preflight=dict(
                tokens=dict(old=tokens, new=tokens),
                profiles=dict(old={}, new={}, configs={n: cfg for n in arms}),
            ),
        )
        generation = cycle.quality.generation()
        generation.update(raw_prompts=["humaneval"], concurrency=2)
        generation["stop"]["humaneval"] = []
        self.prompts = dict(
            longbenchv2=("问1？", "问2\n", "问3  "),
            humaneval=("def one():\n    ", "def two():\n    ", "def three():\n    "),
        )
        templates = {name: digest(["template", cycle.prep.ROLES[name]]) for name in arms}
        self.contract = dict(
            schema="switch-public-diagnostic/v1",
            business_pending=True,
            scope="fixture",
            arm_templates=templates,
            spec=dict(
                environment_sha256=digest("fixture"),
                generation=generation,
                template_sha256=digest(templates),
            ),
            samples={
                ds: [
                    dict(id=digest(p), prompt_sha256=pin(p), reference_sha256=pin("+")) for p in ps
                ]
                for ds, ps in self.prompts.items()
            },
            arms={
                n: dict(
                    arm_sha256=digest(arm),
                    devices=1,
                    settings_sha256=cycle.prep.settings(cfg, True),
                )
                for n, arm in arms.items()
            },
        )

    def capture(self, fault=None, transform=None, datasets=DATASETS):
        @contextmanager
        def factory(name, arm, binding):
            with self.owner.activate(name, arm, binding) as (active, _):
                self.bindings[name] = deepcopy(binding)
                engine = self.engines[name] = Rendering(name == "old_best", fault)
                yield active, engine, engine.sampling, engine, [2]

        def save(raw):
            key = digest(raw)
            self.audit[key] = deepcopy(raw)
            return key

        open_engine = cycle.bind(factory, audit=save, timeout_s=2)

        @contextmanager
        def activate(*args):
            with open_engine(*args) as (active, generate):

                def tapped(*request):
                    reply = generate(*request)
                    if transform:
                        transform(active, reply)
                    return reply

                yield active, tapped

        refs = {ds: ["+"] * len(ps) for ds, ps in self.prompts.items()}
        scorer = dict(score_case=lambda ds, text, ref: (text, text == ref), score_batch=None)
        prepared = self.contract, refs, scorer, self.prompts, {}
        return cycle._capture(self.plan, self.obs, prepared, activate, datasets_to_collect=datasets)

    def test_per_arm_pins_raw_prompts_order_and_private_records(self):
        evidence = self.capture()
        self.assertEqual(len(self.audit), 18)
        self.assertEqual(self.owner.closed, list(cycle.large.ARMS))
        first_ids = {}
        for name, arm in evidence["execution"]["arms"].items():
            self.assertIs(self.bindings[name]["paired_template"], True)
            self.assertEqual(arm["template_sha256"], self.contract["arm_templates"][name])
            self.assertEqual(len(self.engines[name].decoded_inputs), 18)
            for ds, runs in arm["datasets"].items():
                texts = [
                    ("user " + p + " assistant") if ds == "longbenchv2" else p
                    for p in self.prompts[ds]
                ]
                self.assertEqual(len(runs), 3)
                for run in runs:
                    rendering = run["rendering"]
                    self.assertEqual(
                        rendering,
                        dict(
                            rendered_sha256=digest([pin(t) for t in texts]),
                            roundtrip_exact=True,
                            prompt_preserved=True,
                        ),
                    )
                    raw = self.audit[run["run_sha256"]]
                    self.assertEqual(raw["rendering"], rendering)
                    self.assertEqual(digest(raw), run["run_sha256"])
                    first_ids[name] = raw["rows"][0]["input_ids"]
        self.assertNotEqual(first_ids["old_best"], first_ids["new_optimized"])

    def test_lossy_decode_or_altered_prompt_retains_negative_evidence(self):
        for name, ds, field in (
            ("lossy", "humaneval", "roundtrip_exact"),
            ("alter", "longbenchv2", "prompt_preserved"),
        ):
            with self.subTest(fault=name):
                self.setUp()
                for arm in self.capture(fault=name)["execution"]["arms"].values():
                    for run in arm["datasets"][ds]:
                        self.assertIs(run["rendering"][field], False)

    def test_bad_arm_templates_and_formal_collection_fail_before_activation(self):
        templates = self.contract["arm_templates"]
        for value in (
            None,
            {},
            dict(templates, old_best="bad"),
            dict(templates, old_best=digest("changed old template")),
            dict(templates, new_native=digest(1)),
        ):
            self.contract["arm_templates"] = value
            with self.assertRaisesRegex(ValueError, "arm templates"):
                self.capture()
        self.contract["arm_templates"] = templates
        with self.assertRaisesRegex(ValueError, "arm templates"):
            self.capture(datasets=cycle.quality.DATASETS)
        self.assertFalse(self.bindings or self.audit)

    def test_reject_missing_malformed_evidence_and_live_template_drift(self):
        for change in (
            lambda a, r: r.pop("rendering"),
            lambda a, r: r["rendering"].pop("prompt_preserved"),
            lambda a, r: r["rendering"].update(roundtrip_exact=1),
            lambda a, r: r["rendering"].update(rendered_sha256="bad"),
            lambda a, r: a.update(template_sha256=digest("wrong")),
            lambda a, r: a.update(paired_template=False),
        ):
            with self.subTest(change=change):
                self.setUp()
                with self.assertRaises(ValueError):
                    self.capture(transform=change)
                self.assertEqual(self.owner.closed, ["new_native"])

    def test_standard_public_path_never_requests_input_decode_or_new_evidence(self):
        del self.contract["arm_templates"]
        result = self.capture()
        for name, arm in result["execution"]["arms"].items():
            self.assertEqual(arm["template_sha256"], self.contract["spec"]["template_sha256"])
            self.assertNotIn("paired_template", self.bindings[name])
            self.assertFalse(self.engines[name].decoded_inputs)
            for runs in arm["datasets"].values():
                for run in runs:
                    self.assertNotIn("rendering", run)
                    self.assertNotIn("rendering", self.audit[run["run_sha256"]])
