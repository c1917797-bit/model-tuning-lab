"""A cache-disabled query_rewrite reservation cannot validate a HYPIC activation."""

from copy import deepcopy
import unittest

import switch_hypic_mix_cases as mixed
from switch_rewrite_budget_cases import budget, digest, example_price, prep, q, rank, switch_space
from switch_rewrite_cost_cases import synthetic_plan


def ordinary_entry():
    """Keep the original row identities with synthetic token counts and no engine."""
    template = synthetic_plan()
    plan = q.plan(template["arms"], scope="fixture")
    profiles = template["preflight"]["profiles"]
    profiles["configs"]["new_optimized"]["max_num_batched_tokens"] = 4096
    tokens = template["preflight"]["tokens"]
    for role, tok in tokens.items():
        tok["request_order_sha256"] = digest(list(plan["prompts"]))
        tok["requests"] = {
            key: dict(input_tokens=100, prompt_sha256=pin, input_ids_sha256=digest([role, pin]))
            for key, pin in plan["prompts"].items()
        }
    plan["preflight"] = prep._build(plan, profiles, tokens, None)
    return dict(plan=plan, price=example_price(plan))


class ReplayBoundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entry = ordinary_entry()
        cls.book = budget.book([cls.entry])

    def setUp(self):
        self.mix = mixed.MixedReplay()
        self.mix.setUp()
        self.addCleanup(self.mix.doCleanups)
        self.fx = self.mix.fx
        self.case = self.fx.case
        self.case["price"]["card_seconds"] = 10**7
        self.case["space"]["max_num_batched_tokens"] = [4096]
        self.mix.base.refresh()

    def reserved(self, case, rows=()):
        return rank.plan(
            case,
            switch_space.enumerate_space(case),
            self.fx.profile,
            dict(self.fx.policy, case_sha256=digest(case)),
            rows,
            root=self.fx.root,
            rewrite_reserves=self.book,
        )

    def test_reserved_ranking_rejects_mixed_hits_even_for_the_same_knobs(self):
        raw = self.mix.simulate(scale=0.5)
        standalone = self.fx.plan([raw])
        self.assertTrue(standalone["observations"][0]["replay_mix"]["matched"])
        self.assertTrue(standalone["observations"][0]["screening_pass"])
        with self.assertRaisesRegex(ValueError, "HYPIC"):
            self.reserved(dict(self.case, rewrite_reserves_sha256=digest(self.book)))

    def test_direct_attach_rechecks_scope(self):
        f = self.fx
        items = rank.prepare(self.case, f.space, f.profile, f.policy, root=f.root)
        case = dict(self.case, rewrite_reserves_sha256=digest(self.book))
        with self.assertRaisesRegex(ValueError, "HYPIC"):
            budget.attach(case, dict(f.policy, case_sha256=digest(case)), items, self.book)

    def test_budget_rejects_an_old_replay_request_at_handoff(self):
        replay = self.fx.plan()["decision"]["request"]
        plain = dict(self.case, rewrite_reserves_sha256=digest(self.book))
        del plain["hypic_replay"]
        request = self.reserved(plain)["decision"]["request"]
        self.assertEqual(request["candidate"], replay["candidate"])
        result = self.reserved(plain, [self.fx.simulate(request)])
        self.assertEqual(result["decision"]["action"], "screening_pass")
        limit = result["decision"]["screen_budget"]["remaining_ns"]
        bill = budget.account(**self.entry, limit_ns=limit, decision=result)
        self.assertEqual(bill["reasons"], ["diagnostic_only"])

        # An imported decision may predate the planner guard. Check the
        # activation identity independently of the unchanged candidate hash.
        stale = deepcopy(result)
        stale["requests"][-1]["hypic_replay_sha256"] = replay["hypic_replay_sha256"]
        stale["observations"][-1]["request_sha256"] = digest(stale["requests"][-1])
        with self.assertRaisesRegex(ValueError, "HYPIC"):
            budget.account(**self.entry, limit_ns=limit, decision=stale)
