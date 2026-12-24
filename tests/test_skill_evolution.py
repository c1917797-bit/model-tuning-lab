import datetime as dt
import json
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import skill_evolution as e
sys.path.pop(0)


class Evolution(unittest.TestCase):
    def setUp(self):
        data = json.loads((e.ROOT / e.POLICY).read_text(encoding='utf8'))
        self.rules = data['rules']
        self.cases = data['cases']

    def test_outcomes(self):
        found = e.extract(e.ROOT)
        self.assertEqual(found['exp-20261217-mrope-double-buffer']['outcome'], 'rejected')
        self.assertEqual(found['exp-20261221-qwen38-rebuild']['outcome'], 'accepted')
        self.assertEqual(found['exp-20261218-add-example-host-sync']['outcome'], 'review')

    def test_actual_routing(self):
        self.assertFalse(e.compare([], self.rules, self.cases)['missed'])
        self.assertTrue(e.compare(self.rules, self.rules[1:], self.cases)['regressed'])

    def test_review(self):
        for field, value in [('skill_sha256', '0'), ('sha256', '0'), ('skill', 'gone'),
                             ('review_by', '2020-01-01')]:
            with self.subTest(field), self.assertRaises(ValueError):
                e.audit(e.ROOT, [dict(self.rules[0], **{field: value})], dt.date(2026, 12, 24))

    def test_conflict(self):
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            e.audit(e.ROOT, self.rules + [dict(self.rules[0], id='conflict', effect='warn')],
                    dt.date(2026, 12, 24))

    def test_metrics(self):
        a = dict(workload_sha256='a'*64, skill_sha256='b'*64, evidence_sha256='c'*64,
                 elapsed_s=5, npu_seconds=4, repeat_runs=1, interventions=1, failure_recurrences=1,
                 first_pass=0, baseline_reused=0)
        b = dict(a, elapsed_s=3, skill_sha256='d'*64, evidence_sha256='e'*64)
        pair = dict(before=a, after=b)
        self.assertEqual(e.metrics([pair])['elapsed_s']['delta_mean'], -2)
        for k, v in [('workload_sha256', 'f'*64), ('first_pass', 2), ('elapsed_s', -1)]:
            with self.assertRaises(ValueError):
                e.metrics([dict(pair, after=dict(b, **{k: v}))])

        with self.assertRaisesRegex(ValueError, 'reused evidence'):
            e.metrics([pair, dict(before=dict(a, workload_sha256='1'*64),
                                  after=dict(b, workload_sha256='1'*64))])
        slower = dict(before=dict(a, workload_sha256='2'*64, evidence_sha256='3'*64),
                      after=dict(b, workload_sha256='2'*64, evidence_sha256='4'*64, elapsed_s=6))
        timing = e.metrics([pair, slower])['elapsed_s']
        self.assertLess(timing['delta_mean'], 0)
        self.assertEqual(timing['regressed_workloads'], ['2'*64])

    def test_prior_case_retention(self):
        prior = dict(cases=self.cases)
        e.retained_cases(prior, list(reversed(self.cases)))
        with self.assertRaisesRegex(ValueError, 'prior cases'):
            e.retained_cases(prior, self.cases[1:])

    def test_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def git(*args):
                return e.git(root, '-c', 'user.email=test@example.invalid', '-c', 'user.name=Test',
                             '-c', 'commit.gpgSign=false', '-c', 'core.hooksPath=disabled', *args)
            git('init', '-q', '-b', 'codex/test')
            path = root / e.POLICY
            path.parent.mkdir()
            for v in ['old', 'new']:
                path.write_text(v)
                git('add', e.POLICY)
                git('commit', '-qm', v)
            rev = git('rev-parse', 'HEAD')
            self.assertFalse(e.recover(root, rev)['applied'])
            def reject(*args, **kwargs):
                raise ValueError('failed verification')
            with self.assertRaisesRegex(ValueError, 'failed verification'):
                e.recover(root, rev, True, reject)
            self.assertEqual(path.read_text(), 'new')
            e.recover(root, rev, True, lambda *a, **k: None)
            self.assertEqual(path.read_text(), 'old')
            self.assertEqual(git('rev-parse', 'HEAD'), rev)
            with self.assertRaisesRegex(ValueError, 'dirty'):
                e.recover(root, rev)
