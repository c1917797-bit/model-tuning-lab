"""Private weekly review reads committed metadata only."""
import datetime as dt
from decimal import Decimal
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
try:
    import insight_bridge as bridge
finally:
    sys.path.pop(0)


DAY = dt.date(2026,12,29)
TEXT = """\ufeff---
type: inference-signal
status: candidate
decision: verify
primary_source: https://example.com/paper
discovered: 2026-12-29T10:00:00
overall_score: 4
impact_score: 4
novelty_score: 4
urgency_score: 4
evidence_score: 4
relevance_score: 4
---
# Untrusted body
"""


class InsightBridge(unittest.TestCase):
    def test_scoring_window_and_provenance(self):
        result = bridge.classify(TEXT, DAY)
        self.assertEqual(result[:3], ("待核验", Decimal(4), False))
        self.assertEqual(bridge.classify(TEXT,DAY+dt.timedelta(days=7))[0],"窗口外")
        self.assertEqual(bridge.classify(TEXT.replace("https:", "file:"),DAY)[0],"证据不足")
        self.assertEqual(bridge.classify(TEXT.replace("overall_score: 4","overall_score: 4.1"),
                                         DAY)[0],"需复核分数")
        self.assertEqual(bridge.classify(TEXT.replace("status: candidate","status: blocked"),
                                         DAY)[0],"非待核验")

    def test_scope_and_dedup(self):
        paths = [bridge.RADAR+"2026-12/"+str(i)+".md" for i in range(10)]
        def read(repo, op, *args):
            if op == "ls-tree":
                return "\0".join(paths+["other/private.md",bridge.RADAR+"README.md"])
            path = args[-1].split(":",1)[1]
            self.assertIn(path, paths)
            idx = paths.index(path)
            return "bad" if not idx else TEXT.replace("paper","paper"+str(max(2,idx)))
        with patch.object(bridge,"git",read):
            counts, results = bridge.radar(None,"ref",DAY)
        self.assertEqual([counts[k] for k in ("总数","来源重复","格式异常")],[10,1,1])
        self.assertEqual(len(results),5)
