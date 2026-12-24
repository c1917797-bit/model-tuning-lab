import datetime
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import lesson_review as r
from task_cost import measure
sys.path.pop(0)


class Review(unittest.TestCase):
    def test_states(self):
        old = dict(sha256='a'*64, state='adopted', reason='test', skills=['s'], review_by='2027-01-01')
        def check(**updates):
            return r.classify({'a': old, 'new': old}, {'a': dict(old, **updates), 'b': old},
                              datetime.date(2027, 1, 1), {'s'})
        self.assertEqual(check(), dict(a='adopted', new='new', b='missing'))
        self.assertEqual(check(sha256='b'*64)['a'], 'changed')
        self.assertEqual(check(review_by='2026-01-01')['a'], 'expired')
        for s in ('pending', 'retired', 'declined'):
            self.assertEqual(check(state=s)['a'], s)

    def test_history(self):
        prior = {'a': {'state': 'pending'}}
        with self.assertRaises(ValueError):
            r.retain(prior, {})
        r.retain(prior, {'a': dict(previous=r.fingerprint(prior['a']))})

    def test_cost(self):
        events = [dict(event='start', ns=0, workload='w', skill='s'),
                  dict(event='allocate', ns=1000000000, cards=4),
                  dict(event='release', ns=3000000000),
                  dict(event='interventions', ns=3500000000),
                  dict(event='not-first-pass', ns=4000000000, evidence='e')]
        result = measure(events)
        self.assertEqual((result['elapsed_s'], result['npu_seconds'], result['interventions']), (4, 8, 1))
        with self.assertRaises(ValueError):
            measure(events[:2]+events[-1:])
        with self.assertRaises(ValueError):
            measure(events[:1]+events[2:])

    def test_journal_pair(self):
        import subprocess
        import tempfile
        import json
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / 'record'
            def run(journal, *args):
                return subprocess.check_output([sys.executable, '-B', str(r.e.ROOT / 'scripts/task_cost.py'),
                                                str(file) + journal, *args])
            for version in ('a', 'b'):
                file.write_text(version, encoding='utf8')
                run(version, 'start', '--skill', file, '--workload', r.e.ROOT / 'AGENTS.md')
                run(version, 'baseline_reused')
                run(version, 'first-pass', '--evidence', file)
            pairs = json.loads(run('b', 'pair', '--before', str(file) + 'a'))
            self.assertEqual(r.e.metrics(pairs)['baseline_reused']['after_mean'], 1)

    def test_group_integrity(self):
        def run():
            return r.classify(items, ledger, datetime.date(2026, 12, 24), {'s'})
        row = dict(sha256='a'*64, skills=['s'], reason='test', review_by='2027-06-24')
        ledger = dict(a=dict(row, state='adopted', related=['b']),
                      b=dict(row, state='declined', covered_by='a'))
        items = dict(a=row, b=row)
        self.assertEqual(run()['a'], 'adopted')
        items['b'] = dict(row, sha256='b'*64)
        self.assertEqual(run()['a'], 'changed')
        del items['b']
        self.assertEqual(run()['a'], 'changed')
        ledger['b']['covered_by'] = 'c'
        with self.assertRaises(ValueError):
            run()
