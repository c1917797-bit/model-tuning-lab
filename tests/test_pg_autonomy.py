from copy import deepcopy
import json
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pg.gates import learn, paired, verify_extension
from pg.procedural_graph import load, fingerprint, ROOT
from pg.promotion import GRAPH, git, promote
from pg.synthesis import compile_tree, decide, history_rows, observation, strip
sys.path.pop(0)


class Scores:
    def choose(self, prompt, labels):
        return labels[0], {k: -i for i, k in enumerate(labels)}


class Autonomy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = history_rows()
        cls.base = strip(load())
        cls.candidate, cls.report = learn(cls.base, cls.rows, Scores())

    def test_history(self):
        self.assertEqual(self.report['status'], 'improved')
        self.assertEqual([decide(self.candidate, r) for r in self.rows],
                         ['risk','qualify','qualify','risk','qualify'])
        self.assertEqual(strip(self.candidate), self.base)
        self.assertEqual(learn(self.candidate, self.rows, None)[1]['status'], 'unchanged')

    def test_cpu_trace(self):
        receipt = json.loads((ROOT / '.agents/workstreams/pg-autonomy/synthesis.json').read_text())
        steps = iter(receipt['attempts'][-1]['log'])

        class Replay:
            def choose(inner, text, letters):
                s = next(steps)
                self.assertEqual(fingerprint(text), s['prompt'])
                self.assertEqual(letters, ''.join(s['scores']))
                return letters[0], s['scores']

        graph, result = learn(self.base, self.rows, Replay())
        self.assertEqual(result['retained'], receipt['retained'])
        self.assertEqual(graph, self.candidate)

    def test_no_downgrade(self):
        trial = compile_tree(self.base, ['gain', 'qualify', 'risk'])
        with self.assertRaisesRegex(ValueError, 'boundary regression'):
            verify_extension(self.base, trial)
        bad = deepcopy(self.candidate)
        bad['nodes']['quality']['edges']['rejected'] = 'qualify'
        with self.assertRaisesRegex(ValueError, 'protected'):
            verify_extension(self.base, bad)
        with self.assertRaises(ValueError):
            compile_tree(self.base, ['decline', 'review', 'qualify'])

    def test_missing_and_invalid(self):
        r = observation('missing', 'archive', 'train', None, 2, 4)
        self.assertEqual(decide(self.candidate, r), 'reconcile')
        with self.assertRaises(ValueError):
            observation('bad', 'archive', 'train', 3, 5, 4)

    def test_score_without_labels(self):
        answer = dict(id='sample', prediction='5', reference='5')
        record = dict(id='a', scope='frozen', split='train', native=[answer],
                      candidate=[dict(answer, prediction='6')])
        self.assertEqual(paired(record)['goal'], 'risk')
        with self.assertRaises(ValueError):
            paired(dict(record, expected='qualify'))
        with self.assertRaises(ValueError):
            paired(dict(record, candidate=[dict(answer, reference='0')]))
        with self.assertRaises(ValueError):
            paired(dict(record, native=[answer, answer]))
        with self.assertRaisesRegex(ValueError, 'leakage'):
            learn(self.base, [paired(record), paired(dict(record, id='b', split='validation'))], None)

    def test_local_remote(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / 'source'
            remote = Path(tmp) / 'remote.git'
            repo.mkdir()
            git(repo, 'init', '-q', '-b', 'main')
            git(repo, 'init', '--bare', '-q', '-b', 'main', str(remote))
            path = repo / GRAPH
            path.parent.mkdir()
            path.write_text(json.dumps(self.base), 'utf8')
            git(repo, 'add', GRAPH)
            git(repo, '-c', 'user.name=Test', '-c', 'user.email=test@localhost',
                '-c', 'commit.gpgSign=false', 'commit', '-qm', 'fixture')
            git(repo, 'remote', 'add', 'origin', str(remote))
            git(repo, 'push', '-q', 'origin', 'main')
            old = git(repo, 'rev-parse', 'HEAD')

            def failed(stage, base):
                raise ValueError('failed suite')

            with self.assertRaisesRegex(ValueError, 'failed suite'):
                promote(repo, old, self.candidate, failed)
            self.assertEqual(git(remote, 'rev-parse', 'main'), old)

            def passed(stage, base):
                verify_extension(self.base, json.loads((stage / GRAPH).read_text('utf8')))
                self.assertEqual(base, old)

            head = promote(repo, old, self.candidate, passed)
            self.assertEqual(git(remote, 'rev-parse', 'main'), head)
            self.assertEqual(git(remote, 'diff', '--name-only', old, head), GRAPH)
            with self.assertRaisesRegex(ValueError, 'drift'):
                promote(repo, old, self.candidate, passed)
