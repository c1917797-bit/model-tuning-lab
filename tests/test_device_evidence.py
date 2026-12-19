import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import verify_device_evidence as evidence


class DeviceEvidence(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(evidence.RECORD.read_bytes())

    def test_retained_receipt(self):
        evidence.verify(self.data)

    def test_lost_rank(self):
        self.data['quality']['hot']['joined'] -= 64
        with self.assertRaisesRegex(ValueError, 'hot coverage'):
            evidence.verify(self.data)

    def test_changed_rate(self):
        self.data['performance']['sync']['pairs'][0]['tps'][1] += 1
        with self.assertRaisesRegex(ValueError, 'gain'):
            evidence.verify(self.data)

    def test_false_promotion(self):
        self.data['reload']['formal_accepted'] = True
        with self.assertRaisesRegex(ValueError, 'diagnostic scope'):
            evidence.verify(self.data)

    def test_wrong_archive(self):
        self.data['quality']['c1']['sha256'].reverse()
        with self.assertRaisesRegex(ValueError, 'receipt drift'):
            evidence.verify(self.data)
