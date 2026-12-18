import json
import tempfile
import unittest
from pathlib import Path
from score import IDS, score


class DecisionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.write('map.json', {'before':{'label':'M'},'after':{'label':'K'}})
        self.g = {}
        for arm in 'KM':
            (self.root/(arm+'.txt')).write_text(''.join(i+' answer\n' for i in IDS))
            self.g[arm] = {i:['1111',''] for i in IDS}

    def write(self, name, obj):
        (self.root/name).write_text(json.dumps(obj))

    def result(self):
        self.write('grades.json',self.g)
        return score(self.root)['verdict']

    def test_guard(self):
        self.assertEqual(self.result(),'tie')
        self.g['M']['B1'] = ['0011','miss']
        self.assertEqual(self.result(),'directional improvement')
        self.g['K']['B3'] = ['0111','miss']
        self.assertEqual(self.result(),'tradeoff')
        self.g['K']['B3'] = ['1111','']
        self.g['K']['E1'] = ['0111','miss']
        self.assertEqual(self.result(),'tradeoff')
        self.g['K']['E1'] = ['0000','miss']
        self.assertEqual(self.result(),'decline')

    def test_incomplete(self):
        self.g['K']['B1'] = ['0111','']
        with self.assertRaises(ValueError):
            self.result()
        del self.g['K']['B1']
        with self.assertRaises(ValueError):
            self.result()

    def test_short_suite(self):
        (self.root/'tickets.txt').write_text('B1. a\nE1 b\n')
        for arm in 'KM':
            (self.root/(arm+'.txt')).write_text('B1 yes\nE1 no\n')
            self.g[arm] = {i:self.g[arm][i] for i in ('B1','E1')}
        self.assertEqual(self.result(),'tie')
