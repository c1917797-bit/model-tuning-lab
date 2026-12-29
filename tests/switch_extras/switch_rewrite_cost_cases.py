"""Cost arithmetic on in-memory encodings. No corpus, weights or device use."""

from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), str(Path(__file__).parent), *sys.path]):
    import switch_rewrite_metrics_cases as samples
    import switch_rewrite_preflight as prep
    import switch_traffic
    from switch_trial import digest


def example_price(
    plan,
    *,
    prefill_tps=5000,
    decode_tps=1000,
    draft_tps=500,
    startup_ns=2000000,
    release_ns=1000000,
    group_ns=250000,
):
    """Illustrative units only. A mapping allows distinct values per arm."""
    p = plan["preflight"]
    arms = {}
    for name in prep.ROLES:

        def value(x):
            return x[name] if isinstance(x, dict) else x

        cfg = p["profiles"]["configs"][name]
        arms[name] = dict(
            arm_sha256=digest(plan["arms"][name]),
            settings_sha256=p["settings_sha256"][name],
            batches=[
                dict(
                    batch=n,
                    prefill_tps=value(prefill_tps),
                    decode_tps=value(decode_tps),
                    draft_tps=value(draft_tps) if cfg["mtp"] else 0,
                    startup_ns=value(startup_ns),
                    release_ns=value(release_ns),
                    group_ns=value(group_ns),
                )
                for n in (1, 5, 8, 16)
            ],
        )
    return dict(schema="switch-rewrite-price/v1", plan_sha256=digest(plan), arms=arms)


def synthetic_plan(*, old=100, new=100, optimized_mtp=0, max_tokens=16, warmups=1, repeats=3):
    base = samples.sample_plan(primary=320, extra=37)
    base.update(max_tokens=max_tokens, warmups=warmups, repeats=repeats)
    for arm in base["arms"].values():
        arm["devices"] = 4
    case = json.loads((ROOT / "configs/switch_joint.json").read_text(encoding="utf-8"))
    case["baseline"]["prefill_chunk"] = 256
    profiles = dict(
        new=case,
        old=deepcopy(case),
        configs={
            name: dict(case["baseline"], mtp=optimized_mtp if name == "new_optimized" else 0)
            for name in prep.ROLES
        },
    )
    tokens = {}
    for role, name, size in (("old", "old_best", old), ("new", "new_native", new)):
        tokens[role] = dict(
            schema="switch-rewrite-tokenizer/v1",
            config_sha256=case["model"]["config_sha256"],
            tokenizer_bundle_sha256=base["arms"][name]["tokenizer_sha256"],
            tokenizer_json_sha256=digest(["test-tokenizer", role]),
            tokenizers_version="fixture",
            vocab_size=128,
            max_position_embeddings=case["model"]["max_position_embeddings"],
            request_order_sha256=digest(list(base["prompts"])),
            weights_verified=False,
            service_evidence=False,
            requests={
                k: dict(
                    input_tokens=size[i] if isinstance(size, list) else size,
                    prompt_sha256=prompt,
                    input_ids_sha256=digest(["test-ids", role, i]),
                )
                for i, (k, prompt) in enumerate(base["prompts"].items())
            },
        )
    return dict(base, preflight=prep._build(base, profiles, tokens, None))


with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import switch_rewrite_cost as cost


class RewriteCost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = synthetic_plan()

    def test_generic_cost_shortcut_misses_padding_extra_sessions_and_group_overhead(self):
        plan = self.plan
        price = example_price(
            plan, prefill_tps=10**9, decode_tps=10**9, startup_ns=1000, release_ns=100, group_ns=50
        )
        # A naive adaptation prices 357 requests as one activation per width.
        cfg = plan["preflight"]["profiles"]["configs"]["new_native"]
        case = dict(
            price=dict(prefill_tps=10**9, decode_tps=10**9, setup_s=1100 / 10**9, card_seconds=99),
            baseline=cfg,
            workloads=[dict(batch=357, input_tokens=100, output_tokens=16) for _ in range(4)],
        )
        old = round(2 * 10**9 * switch_traffic.cost(case, cfg, 3))
        self.assertEqual(old, 10883072)
        result = cost.estimate(plan, price)
        counts = result["counts"]
        # Two stages, two arms and four rounds per stage. 444 main and 53 tail groups.
        self.assertEqual(counts["scheduled_requests"], 16 * (357 + 360 + 360 + 368))
        self.assertEqual(counts["padding"], 16 * (3 + 3 + 11))
        self.assertEqual(counts["groups"], 16 * (444 + 53))
        self.assertEqual(counts["activations"], 16 * 4 * 2)
        self.assertEqual(result["total_ns"], 4 * (23120 * 116 + 7952 * 50 + 128 * 1100))
        self.assertEqual(result["total_ns"] - old, 126208 + 1590400 + 281600)
        self.assertEqual(result["stage_ns"]["front"], dict(batches=5602560, coverage=838080))
        self.assertFalse(
            any(
                result[k]
                for k in (
                    "timing_measured",
                    "device_requested",
                    "service_evidence",
                    "deployment_permitted",
                )
            )
        )

    def test_asymmetric_lengths_rates_and_alternation_match_independent_oracle(self):
        plan = synthetic_plan(
            old=[i + 20 for i in range(357)],
            new=[400 - i for i in range(357)],
            optimized_mtp=1,
            warmups=2,
            repeats=5,
        )
        price = example_price(
            plan,
            prefill_tps={"new_native": 3333, "old_best": 7001, "new_optimized": 4321},
            decode_tps=37,
            draft_tps=41,
            startup_ns=13,
            release_ns=37,
            group_ns=17,
        )
        price["arms"]["new_optimized"]["batches"][-1]["decode_tps"] = 43
        frozen = deepcopy((plan, price))
        result = cost.estimate(plan, price)
        self.assertEqual((plan, price), frozen)
        grand = 0
        for stage, control in (("front", "new_native"), ("comparison", "old_best")):
            for section in ("batches", "coverage"):
                single = 0
                for i, width in enumerate((1, 5, 8, 16)):
                    record = result["batches"][i]["stages"][stage][section]
                    names = [control, "new_optimized"]
                    self.assertEqual(
                        [x["order"] for x in record["rounds"]],
                        [names, names[::-1], names, names[::-1], names, names[::-1], names],
                    )
                    self.assertEqual(
                        [x["warmup"] for x in record["rounds"]], [True] * 2 + [False] * 5
                    )
                    for name in names:
                        costs = record["per_activation"][name]
                        rates = price["arms"][name]["batches"][i]
                        seq = (
                            list(range(320))
                            if section == "batches"
                            else list(range(320, 357)) + list(range(-37 % width))
                        )
                        group_ns = []
                        for k in range(0, len(seq), width):
                            size = sum(
                                (20 + j if name == "old_best" else 400 - j)
                                for j in seq[k : k + width]
                            )
                            pre = Fraction(size * 10**9, rates["prefill_tps"])
                            dec = Fraction(width * 16 * 10**9, rates["decode_tps"])
                            extra = (
                                Fraction(width * 15 * 10**9, 41)
                                if name == "new_optimized"
                                else Fraction(0)
                            )
                            group_ns.append(
                                4 * (pre.__ceil__() + dec.__ceil__() + extra.__ceil__() + 17)
                            )
                        self.assertEqual(costs["group_card_ns"], group_ns)
                        self.assertEqual(costs["total_ns"], sum(group_ns) + 4 * (13 + 37))
                        single += costs["total_ns"]
                self.assertEqual(result["warmup_ns"][stage][section], 2 * single)
                self.assertEqual(result["measured_ns"][stage][section], 5 * single)
                self.assertEqual(result["stage_ns"][stage][section], 7 * single)
                grand += 7 * single
        self.assertEqual(result["total_ns"], grand)
        self.assertEqual(sum(b["total_ns"] for b in result["batches"]), grand)
        self.assertEqual(result["counts"]["draft_tokens"], 2 * 7 * 1445 * 15)
        self.assertNotEqual(result["stage_ns"]["front"], result["stage_ns"]["comparison"])
        json.dumps(result, allow_nan=False)

    def test_per_group_rounding_and_large_integer_accounting(self):
        for n in (1, 7, 9, 2**30 + 1):
            self.assertEqual(cost._duration(n, 3), Fraction(n * 10**9, 3).__ceil__())
        setup = 2**53 + 1
        price = example_price(
            self.plan,
            prefill_tps=10**18,
            decode_tps=10**18,
            startup_ns=setup,
            release_ns=0,
            group_ns=0,
        )
        result = cost.estimate(self.plan, price)
        # Each non-empty phase takes at least one ns in every group.
        self.assertEqual(result["total_ns"], (128 * setup + 7952 * 2) * 4)
        self.assertIs(type(result["total_ns"]), int)

    def test_no_draft_discount_and_no_draft_rounds_after_a_single_output(self):
        durations = []
        for limit in (1, 16):
            prices = []
            for depth in (0, 1):
                plan = synthetic_plan(max_tokens=limit, optimized_mtp=depth)
                price = example_price(plan, draft_tps=10**9)
                row = cost.estimate(plan, price)
                self.assertEqual(row["counts"]["output_tokens"], 23120 * limit)
                prices.append(row["total_ns"])
            durations.append(prices[1] - prices[0])
        self.assertEqual(durations, [0, 4 * 2 * 4 * 1445 * 15])

    def test_invalid_rate_units_and_unknown_fields(self):
        plan = synthetic_plan(optimized_mtp=1)
        for field, value in (
            ("batch", True),
            ("prefill_tps", False),
            ("decode_tps", 0),
            ("draft_tps", 0),
            ("startup_ns", -1),
            ("release_ns", 0.0),
            ("group_ns", True),
            ("group_ns", float("inf")),
            ("cache_discount", 1),
        ):
            with self.subTest(field=field, value=value):
                price = example_price(plan)
                price["arms"]["new_optimized"]["batches"][0][field] = value
                with self.assertRaises(ValueError):
                    cost.estimate(plan, price)
        price = example_price(plan)
        with self.assertRaises(ValueError):
            cost.estimate(plan, dict(price, card_seconds=123))

    def test_bad_pins_missing_roles_and_mutated_inputs_are_rejected(self):
        price = example_price(self.plan)
        for field in ("settings_sha256", "arm_sha256"):
            bad = deepcopy(price)
            bad["arms"]["old_best"][field] = digest("wrong")
            with self.assertRaises(ValueError):
                cost.estimate(self.plan, bad)
        bad = deepcopy(price)
        del bad["arms"]["old_best"]
        with self.assertRaises(ValueError):
            cost.estimate(self.plan, bad)
        with self.assertRaises(ValueError):
            cost.estimate(dict(self.plan, repeats=4), price)
        for change in ("missing", "tokens", "length", "cfg", "feasible", "capacity"):
            plan = deepcopy(self.plan)
            p = plan["preflight"]
            if change == "missing":
                del plan["preflight"]
            elif change == "tokens":
                del p["tokens"]["old"]
            elif change == "length":
                next(iter(p["tokens"]["old"]["requests"].values()))["input_tokens"] -= 1
            elif change == "cfg":
                p["profiles"]["configs"]["old_best"]["chunked_prefill"] = False
            elif change == "feasible":
                p["feasible"] = False
            else:
                p["capacity"]["new_optimized"]["batches"][2]["feasible"] = False
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    cost.estimate(plan, dict(price, plan_sha256=digest(plan)))


if __name__ == "__main__":
    unittest.main()
