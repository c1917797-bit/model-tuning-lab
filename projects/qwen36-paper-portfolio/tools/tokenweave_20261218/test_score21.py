import unittest

from score21 import classify


class RetainRawVerdict(unittest.TestCase):
    def test_mask_requires_exact_conditions(self):
        def event(target="b", margin=1., stop=("a",), emitted=1, role="rejected", drafts=1):
            return classify(target, "a", "b", margin, stop, emitted, 512, role, drafts)
        self.assertEqual(event(), "consistent_with_min_tokens")
        self.assertEqual(event(target="a"), "raw")
        self.assertEqual(event(margin=0.), "raw")
        for change in (dict(target="c"), dict(stop=()), dict(stop=("a", "b")),
                       dict(emitted=512), dict(role="bonus"), dict(drafts=0)):
            self.assertEqual(event(**change), "unexplained")
