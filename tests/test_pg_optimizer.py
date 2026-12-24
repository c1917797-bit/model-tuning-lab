import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pg.history import cases
from pg.optimizer import edit_graph, extend, optimize, split
from pg.procedural_graph import ROOT, load, fingerprint
from pg.qwen_cpu import MODEL, QwenCPU
from pg.synthesis import strip
sys.path.pop(0)


class Fake:
    def __init__(self):
        self.prompts = []

    def choose(self, prompt, labels):
        self.prompts.append(prompt)
        values = {k: int(f'{k}. risk ' in prompt) for k in labels}
        return max(values, key=values.get), values


class Optimizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history = cases()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.graph = strip(load())  # Preserve the pre-extension CPU fixture.
        self.train, self.valid = split(self.history)
        self.model = Fake()

    def broken(self):
        self.graph['nodes']['quality']['edges']['rejected'] = 'qualify'

    def test_perfect_no_cost(self):
        graph, report = optimize(self.graph, self.train, self.valid, self.model, self.root)
        self.assertEqual(graph, self.graph)
        self.assertEqual(report['rounds'], [])

    def test_holdout_blind(self):
        self.broken()
        graph, report = optimize(self.graph, self.train, self.valid, self.model, self.root)
        self.assertEqual(graph, strip(load()))
        self.assertEqual(report['initial'], 1)
        self.assertEqual(report['final'], 2)
        self.assertNotIn('inconclusive', self.model.prompts[0])
        self.assertNotEqual(graph, self.graph)

    def test_validation_regression(self):
        self.broken()
        self.valid['control'] = ('quality', 'rejected', 'qualify')
        graph, report = optimize(self.graph, self.train, self.valid, self.model, self.root, 1)
        self.assertEqual(graph, self.graph)
        self.assertEqual(report['rounds'][0]['reason'], 'validation regression')
        _, again = optimize(self.graph, self.train, self.valid, self.model, self.root, 1)
        self.assertIn('risk', again['rounds'][0]['avoided'])

    def test_gate_and_topology(self):
        for target in ['review', 'kernel', 'lifecycle']:
            with self.assertRaises(ValueError):
                edit_graph(self.graph, dict(node='quality', outcome='rejected', target=target))
        change = dict(node='quality', outcome='rejected', target='check_risk')
        inserted = edit_graph(self.graph, change)
        self.assertIn('check_risk', inserted['nodes'])
        self.assertEqual(edit_graph(inserted, dict(change, target='risk')), self.graph)

    def test_overlap(self):
        row = dict(id='train', source_sha256='1'*64, split='train', node='quality',
                   outcome='rejected', expected='risk')
        with self.assertRaises(ValueError):
            extend(self.graph, self.history, [row, dict(row, id='other', split='validation')])
        with self.assertRaises(ValueError):
            optimize(self.graph, self.train, self.train, self.model, self.root)

    def test_budget(self):
        with self.assertRaises(ValueError):
            optimize(self.graph, self.train, self.valid, self.model, self.root, 17)

    def test_recorded_cpu_choices(self):
        # Replay persisted logits, without claiming the offline suite re-ran the LLM.
        receipt = json.loads((ROOT / '.agents/workstreams/pg-llm-refiner/cpu-evidence.json').read_text())
        self.assertEqual(MODEL, receipt['weights'])
        self.broken()
        expected = receipt['calls']
        self.assertEqual(fingerprint(self.graph), receipt['fault_graph'])

        class Recorded:
            def choose(inner, prompt, labels):
                call = expected.pop(0)
                self.assertEqual(call['prompt'], fingerprint(prompt))
                self.assertEqual(''.join(call['logits']), labels)
                return max(labels, key=call['logits'].get), call['logits']

        graph, report = optimize(self.graph, self.train, self.valid, Recorded(), self.root, 8)
        self.assertEqual(expected, [])
        self.assertEqual(graph, strip(load()))
        self.assertEqual([x['edit']['target'] for x in report['rounds']], receipt['targets'])
        self.assertEqual([report['initial'], report['final']], [1, 2])
