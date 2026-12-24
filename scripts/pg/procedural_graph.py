"""Acyclic procedure graph. Every transition requires an explicit observation."""
import hashlib
import json
from pathlib import Path

from check_skill_registry import mapping

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / '.agents/paper-graph.json'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate(graph):
    registry = mapping((ROOT / '.agents/skills.registry.yaml').read_text('utf8'), 'registry')
    active = {s['id'] for s in registry['skills'] if s['status'] in ('experimental', 'stable')}
    nodes = graph['nodes']
    require(graph['version'] == 1 and graph['start'] == 'fit', 'unknown graph')
    visited = set()

    def visit(name, path):
        require(name in nodes and name not in path, f'unknown target or cycle {name}')
        if name in visited:
            return
        node = nodes[name]
        require(node['skill'] in active and node['action'].strip(), f'invalid node {name}')
        for label, target in node['edges'].items():
            require(label.strip(), 'empty condition')
            visit(target, path | {name})
        visited.add(name)

    visit(graph['start'], set())
    require(set(nodes) == visited, 'unreachable nodes')
    # A proposal may become more conservative, never bypass a required gate.
    protected = {'quality': ('performance', 'improved'), 'lifecycle': ('quality', 'passed'),
                 'review': ('lifecycle', 'restored'), 'kernel': ('profile', 'kernel'),
                 'performance': None}
    for name, node in nodes.items():
        for label, target in node['edges'].items():
            if target == 'performance':
                require((name, label) in {('candidate', 'retained'), ('poll', 'complete'),
                                          ('canary', 'passed')}, 'unsafe performance entry')
            elif target in protected:
                require(protected[target] == (name, label), f'gate skipped: {target}')
    return graph


def load():
    return validate(mapping(PATH.read_text('utf8'), str(PATH)))
