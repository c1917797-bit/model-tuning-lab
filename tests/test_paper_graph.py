from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pg.graph_refiner import contrast, evaluate, propose
from pg.history import cases
from pg.next_action import advise
from pg.procedural_graph import load, validate
from pg.trajectory_recorder import begin, record, write
sys.path.pop(0)


class PaperGraph(unittest.TestCase):
    def setUp(self):
        self.graph = load()
        self.trace = begin(self.graph, 'HYPIC', 'fixture')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def advance(self, *labels):
        for label in labels:
            self.trace = record(self.graph, self.trace, label, 'fixture', 'test-record')
        return advise(self.graph, self.trace)

    def test_existing_evidence(self):
        result = self.advance('eligible', 'retained', 'compatible', 'retained', 'improved', 'rejected')
        self.assertEqual(result['node'], 'risk')
        self.assertTrue(result['terminal'])
        self.assertFalse(result['deployment'])
        with self.assertRaises(ValueError):
            self.advance('passed')

    def test_monitor(self):
        result = self.advance('eligible', 'retained', 'compatible', 'uncertain')
        self.assertEqual(result['node'], 'poll')
        self.assertFalse(result['authorized_to_run'])

    def test_operator(self):
        self.advance('eligible', 'retained', 'compatible', 'retained', 'flat')
        self.assertEqual(self.advance('kernel')['node'], 'kernel')

    def test_unknown_scope_and_missing_evidence(self):
        for scope, ref in [('other', 'test'), ('fixture', '')]:
            with self.assertRaises(ValueError):
                record(self.graph, self.trace, 'eligible', scope, ref)
        with self.assertRaises(ValueError):
            self.advance('improved')

    def test_resume_and_tamper(self):
        self.advance('eligible', 'retained')
        path = self.directory / 'snapshot.json'
        write(path, self.trace)
        with self.assertRaises(FileExistsError):
            write(path, self.trace)
        saved = json.loads(path.read_text())
        self.assertEqual(advise(self.graph, saved)['node'], 'baseline')
        saved['events'][0]['evidence'] = 'edited'
        with self.assertRaises(ValueError):
            advise(self.graph, saved)
        self.graph['nodes']['fit']['action'] += ' changed'
        with self.assertRaises(ValueError):
            advise(self.graph, self.trace)

    def test_structure(self):
        for target in ['unknown', 'fit', 'review', 'kernel', 'performance']:
            with self.assertRaises(ValueError):
                graph = deepcopy(self.graph)
                graph['nodes']['fit']['edges']['incomplete'] = target
                validate(graph)

    def test_replay_and_refusal_memory(self):
        checks = cases()
        self.assertTrue(all(evaluate(self.graph, checks).values()))
        edit = dict(node='quality', outcome='rejected', target='qualify')
        result = propose(self.graph, edit, checks, self.directory)
        self.assertIn('oct-r19-longbench', result['reason'])
        self.assertEqual(propose(self.graph, edit, checks, self.directory)['status'], 'remembered')
        self.assertEqual(self.graph, load())

    def test_candidate_only_when_gain_without_loss(self):
        # Deliberately break a decision in a copy, then recover with independent C16 case.
        self.graph['nodes']['quality']['edges']['rejected'] = 'qualify'
        self.trace = begin(self.graph, 'HYPIC', 'fixture')
        self.advance('eligible', 'retained', 'compatible', 'retained', 'improved', 'rejected')
        success = dict(trace=self.trace, taken='risk', correct=True, review='reviewed correction')
        failure = dict(trace=self.trace, taken='qualify', correct=False, review='wrong route')
        edit = contrast(self.graph, success, failure)
        checks = cases()
        del checks['oct-r19-longbench']
        result = propose(self.graph, edit, checks, self.directory)
        self.assertEqual(result['status'], 'review_required')
        self.assertEqual(result['after'], result['before'] + 1)
        self.assertNotEqual(result['candidate'], self.graph)
        self.assertEqual(result['candidate'], load())

    def test_cli_snapshot(self):
        import subprocess
        cli = [sys.executable, '-B', str(Path(__file__).resolve().parents[1] / 'scripts/paper_graph.py')]
        first = self.directory / 'first.json'
        second = self.directory / 'second.json'
        subprocess.check_output(cli + ['start', 'HYPIC', 'test-scope', first])
        subprocess.check_output(cli + ['step', first, 'eligible', 'test-scope', 'test-evidence', second])
        result = json.loads(subprocess.check_output(cli + ['next', second]))
        self.assertEqual(result['node'], 'source')
        self.assertEqual(result['skill'], 'paper-to-ascend-reproduction')
