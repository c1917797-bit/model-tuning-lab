"""Small local checkpoints and test-only trace schemas. No model or service execution."""

from copy import deepcopy
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import unittest
from unittest.mock import patch

import switch_large_dispatch_cases as previous
import switch_large_layout_cases as hybrid
from switch_rewrite_tokenizer_cases import make_bundle

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import switch_adaptation as adaptation
    import switch_ascend_state as state
    import switch_ascend_screen as screening
    from switch_trial import digest, script_id


def _write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def _schema_example(folder, ticket, runtime, *, scope="service", producer=None):
    """Emit local validator inputs only for the one-layer isolated fixture."""
    folder.mkdir()
    case, work = ticket["case"], ticket["integration_request"]
    spec = work["state_probe"]
    assert spec["layer_types"] == ["full_attention"] and spec["vocab_size"] == 259
    name = work["selected"][0]["name"]
    checks = {
        name: dict(
            delivery="configuration",
            covers=work["selected"][0]["covers"],
            settings=case["baseline"],
        )
    }
    binding = digest([[name], checks])
    _write(folder / "bindings.json", dict(active=[name], checks=checks))
    steps = []
    for i in range(spec["decode_steps"] + 1):

        def tensor(role, shape):
            return dict(dtype="FP32", shape=shape, sha256=digest(["shape test", role, i]))

        n = spec["prompt_tokens"] + i
        steps.append(
            dict(
                input_sha256=steps[-1]["token_sha256"] if i else spec["input_sha256"],
                cache_before_sha256=state.trace.cache_digest(steps[-1]["layers"]) if i else None,
                logits=tensor("logits", [1, 259]),
                token_sha256=digest(["token", i]),
                layers=[
                    dict(
                        hidden=tensor("hidden", [1, 1 if i else n, 4]),
                        key=tensor("key", [1, 1, n, 2]),
                        value=tensor("value", [1, 1, n, 2]),
                    )
                ],
            )
        )
    seen = set()
    for arm in ("native", "adapted"):
        row = dict(
            schema="switch-state-trace/v1",
            scope=scope,
            arm=arm,
            request_sha256=digest(work),
            runtime_sha256=runtime,
            input_sha256=spec["input_sha256"],
            weights_sha256=spec["weights_sha256"],
            producer_sha256=producer or digest("validator test only"),
            runs=[dict(run_id=digest([arm, j]), steps=steps) for j in range(spec["repeats"])],
        )
        if arm == "adapted":
            row["binding_sha256"] = binding
        summary = state.trace.summarize(row, work, case, arm, binding, seen)
        _write(folder / (arm + ".trace.json"), row)
        _write(folder / (arm + ".json"), summary)
    result = adaptation.prepare(folder, work, case, "test-author")
    today = date.today().isoformat()
    _write(
        folder / "review.json",
        dict(
            schema="switch-integration-review/v1",
            reviewer="test-reviewer",
            state="adopted",
            result_sha256=result["result_sha256"],
            reviewed_on=today,
            review_by=today,
        ),
    )


class AscendState(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fx = previous.LargeDispatch
        cls.addClassCleanup(fx.doClassCleanups)
        fx.setUpClass()
        cls.old, cls.new, cls.case, catalog = fx.args
        cls.catalog = deepcopy(catalog)
        cls.catalog["options"]["reuse"].update(mode="adapt", kind="configuration")
        cls.original = digest(cls.case)
        cls.quote = state.prepare(cls.old, cls.new, cls.case, cls.catalog)
        cls.runtime = fx.review["new_native"]["runtime_sha256"]
        cls.review = dict(
            fx.review, case_sha256=digest(cls.quote["case"]), catalog_sha256=digest(cls.catalog)
        )
        cls.path = cls.old.parent / "quote-review"
        _schema_example(cls.path, cls.quote, cls.runtime)

    def verify(self, ticket, path, runtime=None):
        return state.verify(
            self.old,
            self.new,
            ticket,
            ticket_sha256=digest(ticket),
            integration=path,
            runtime_sha256=runtime or self.runtime,
        )

    def test_exact_quote_and_unchanged_unpriced_inputs(self):
        ticket = self.quote
        self.assertEqual(self.original, digest(self.case))
        self.assertNotIn("state_probe", self.case)
        self.assertEqual(ticket["action"], "review_integration")
        self.assertEqual(ticket["state_probe"]["input_sha256"], digest(ticket["prompt_ids"]))
        self.assertEqual(ticket["state_probe"]["prompt_tokens"], 32)
        self.assertEqual(
            ticket["state_probe"]["weights_sha256"],
            self.case["checkpoints"]["target"]["weights_sha256"],
        )
        self.assertFalse(ticket["service_evidence"] or ticket["device_requested"])
        self.assertEqual(self.verify(ticket, self.path)["integration"]["scope"], "service")
        with self.assertRaises(ValueError):
            self.verify(ticket, self.path, digest("different runtime"))
        with self.assertRaises(ValueError):
            state.prepare(self.old, self.new, ticket["case"], self.catalog, prompt_ids=[42])
        for ids in ([], [True], [-1], [259], [1] * 513):
            with self.assertRaises(ValueError):
                state.prepare(self.old, self.new, self.case, self.catalog, prompt_ids=ids)
        for kwargs in (dict(decode_steps=0), dict(repeats=1), dict(decode_steps=17)):
            with self.assertRaises(ValueError):
                state.prepare(self.old, self.new, self.case, self.catalog, prompt_ids=[1], **kwargs)

    def test_reject_offline_producer_or_proof_and_changed_case(self):
        for flag in (dict(scope="offline"), dict(synthetic=True), dict(offline=True)):
            with self.assertRaises(ValueError):
                state.prepare(self.old, self.new, dict(self.case, **flag), self.catalog)
        folder = self.old.parent / "offline-review"
        _schema_example(folder, self.quote, self.runtime, scope="offline")
        with self.assertRaises(ValueError):
            self.verify(self.quote, folder)
        with self.assertRaisesRegex(ValueError, "offline producer"):
            _schema_example(
                self.old.parent / "relabeled",
                self.quote,
                self.runtime,
                producer=script_id("switch_state_capture.py"),
            )
        for field in ("case", "prompt_ids", "integration_request"):
            item = deepcopy(self.quote)
            if field == "case":
                item[field]["baseline"]["batch"] += 1
            elif field == "prompt_ids":
                item[field][0] = 42
            else:
                item[field]["state_probe"]["layer_types"] = []
            with self.assertRaises(ValueError):
                self.verify(item, self.path)

    def test_screen_rebuilds_reserves_and_binds_an_empty_allocation(self):
        def allocate(book):
            header = dict(
                schema=state.budget.funding.SCHEMA,
                allocation_sha256=digest("local test grant"),
                hardware_sha256=self.review["hardware_sha256"],
                clock_sha256=digest("local test clock"),
                limit_ns=10**16,
                rewrite_reserves_sha256=digest(book),
                diagnostic_sha256=None,
            )
            data = dict(header=header, leases=[], screen_failures=[])
            return data, digest(data)

        def prepare(allocation):
            return state.screen(
                self.old,
                self.new,
                self.quote["case"],
                self.catalog,
                review=self.review,
                review_sha256=digest(self.review),
                integration=self.path,
                allocation=allocation,
            )

        ticket = prepare(allocate)
        self.assertEqual(ticket["state_probe"], self.quote["state_probe"])
        self.assertNotEqual(ticket["request_sha256"], self.quote["request_sha256"])
        self.assertEqual(
            set(ticket["case"]) - set(self.quote["case"]),
            {state.budget.PIN, state.budget.funding.PIN},
        )
        with self.assertRaises(ValueError):
            self.verify(ticket, self.path)
        folder = self.old.parent / "screen-review"
        _schema_example(folder, ticket, self.runtime)
        self.assertEqual(self.verify(ticket, folder)["phase"], "screen")
        with self.assertRaises(ValueError):
            self.verify(self.quote, folder)
        with self.assertRaises(ValueError):
            state.prepare(self.old, self.new, ticket["case"], self.catalog)
        with self.assertRaises(ValueError):
            prepare(allocate({"another": "book"}))

    def test_no_service_work_for_reuse_or_unreviewed_implementation(self):
        catalog = deepcopy(self.catalog)
        for mode, expected in (("reuse", "profile_and_tune"), ("new", "review_implementation")):
            catalog["options"]["reuse"].update(mode=mode)
            ticket = state.prepare(self.old, self.new, self.case, catalog, prompt_ids=[3, 4])
            self.assertEqual(ticket["action"], expected)
            with self.assertRaises(ValueError):
                self.verify(ticket, self.path)

    def test_changed_tokenizer_cannot_skip_target_reference_review(self):
        changed = shutil.copytree(self.new, self.new.parent / "different-tokenizer")
        with (changed / "tokenizer_config.json").open("a", encoding="utf-8") as file:
            file.write("\n")
        case, catalog = deepcopy((self.case, self.catalog))
        target = case["checkpoints"]["target"]
        case["checkpoints"]["target"] = state.checkpoint.pin(
            state.checkpoint.inventory(changed), target["name"], target["revision"]
        )
        catalog["checkpoints_sha256"] = digest(case["checkpoints"])
        del catalog["target_references"]
        ticket = state.prepare(self.old, changed, case, catalog)
        self.assertEqual(ticket["action"], "review_tokenizer")
        self.assertIsNone(ticket["integration_request"])
        self.assertIsNone(ticket["request_sha256"])

    def test_27b_shared_boundary_and_64_layer_shape_without_weights(self):
        root = make_bundle(self.old.parent / "hybrid-metadata")
        cfg = hybrid.fixture()
        cfg["text_config"].update(vocab_size=259, bos_token_id=258, eos_token_id=258)
        _write(root / "config.json", cfg)
        _write(root / "generation_config.json", dict(eos_token_id=[258, 257]))
        p = root / "tokenizer_config.json"
        _write(p, dict(json.loads(p.read_bytes()), eos_token="<|endoftext|>"))
        key, text = next(iter(state.dispatch.pair.dataset.corpus().items()))
        tok = state.tokens.inspect(root, {key: text})
        item = tok["requests"][key]
        screen_case = dict(
            workloads=[dict(batch=1, input_tokens=item["input_tokens"], output_tokens=16)]
        )
        pin = sha256(text.encode()).hexdigest()
        groups = [[dict(id=key, prompt_sha256=pin, answer_sha256=digest([1, 2]))]]
        inputs = screening.preflight(root, screen_case, groups, [[text]], tok)
        self.assertEqual(inputs, {pin: item["input_ids_sha256"]})
        with self.assertRaisesRegex(ValueError, "different screening tokenizer"):
            screening.preflight(
                root, screen_case, groups, [[text]], dict(tok, tokenizer_bundle_sha256=digest(42))
            )
        case = deepcopy(self.case)
        arch = state.checkpoint.inspect_config(root)
        case["model"].update(structure=arch["features"], layer_types=arch["layer_types"])
        case["checkpoints"]["target"]["tokenizer_bundle_sha256"] = tok["tokenizer_bundle_sha256"]
        ids, frozen = state._freeze(root, case, None, 3, 3)
        self.assertEqual(frozen["layer_types"].count("linear_attention"), 48)
        self.assertEqual(frozen["layer_types"].count("full_attention"), 16)
        self.assertEqual(frozen["input_sha256"], digest(ids))
        self.assertEqual(len(ids), 32)
