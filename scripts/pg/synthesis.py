"""Learn an acyclic decision program from scored observations, with bounded search."""
from copy import deepcopy
import json

from .procedural_graph import require, fingerprint, validate

ANCHOR = 'paired_observations'
PREFIX = 'learned_'
QUESTIONS = {
    'decline': 'Is the candidate correct count below the matched native count?',
    'gain': 'Is the candidate correct count above the matched native count?',
    'equal': 'Are the two correct counts equal?',
    'perfect': 'Is every candidate answer correct?',
    'paired': 'Are both scores present with identical sample identities?',
}
LEAVES = {'risk', 'qualify', 'reconcile'}


def observation(key, source, split, a, b, total):
    require(split in ('train', 'validation') and key and source, 'bad provenance')
    require(type(total) is int and total > 0, 'empty population')
    known = a is not None and b is not None
    for v in (a, b):
        require(v is None or type(v) is int and 0 <= v <= total, 'invalid score')
    facts = dict(paired=known, decline=known and b < a, gain=known and b > a,
                 equal=known and b == a, perfect=known and b == total)
    # A triage signal only. Never change a study's recorded statistical verdict.
    goal = ('risk' if a - b > 0 else 'qualify') if known else 'reconcile'
    return dict(id=key, source=source, split=split, facts=facts, goal=goal)


def history_rows():
    import replay_skill_workflows as old
    import verify_device_evidence as device
    quality = old.replay(old.load())['ascend-model-quality-evaluation']
    receipt = json.loads(device.RECORD.read_bytes())
    device.verify(receipt)
    rows = []
    for name in ('longbench', 'gsm8k'):
        s = quality[name]
        rows.append(observation('r19-'+name, old.archive.HISTORY, 'train',
                                *s['correct'], s['responses_per_arm']))
    for name in ('c1', 'full', 'hot'):
        s = receipt['quality'][name]
        rows.append(observation('dec-'+name, fingerprint(s['sha256']), 'validation',
                                *s['correct'], 1319))
    return rows


def strip(graph):
    result = deepcopy(graph)
    nodes = result['nodes']
    nodes['quality']['edges'].pop(ANCHOR, None)
    for name in list(nodes):
        if name.startswith(PREFIX):
            del nodes[name]
    return result


def decide(graph, row):
    node = graph['nodes']['quality']['edges'].get(ANCHOR, 'reconcile')
    for _ in range(len(QUESTIONS)+1):
        if node in LEAVES:
            return node
        step = graph['nodes'][node]
        value = row['facts'][step['feature']]
        node = step['edges']['yes' if value else 'no']
    raise ValueError('decision depth')


def compile_tree(graph, tree):
    candidate = strip(graph)
    nodes = candidate['nodes']

    def build(t, used):
        if isinstance(t, str):
            require(t in LEAVES, 'unsafe leaf')
            return t
        feature, yes, no = t
        require(feature in QUESTIONS and feature not in used, 'invalid predicate')
        edges = {k: build(child, used | {feature}) for k, child in [('yes', yes), ('no', no)]}
        edges['unknown'] = 'reconcile'
        name = PREFIX + feature + '_' + fingerprint(edges)[:12]
        nodes[name] = dict(feature=feature, action=QUESTIONS[feature],
                           skill='ascend-model-quality-evaluation', edges=edges)
        return name

    nodes['quality']['edges'][ANCHOR] = build(tree, set())
    return validate(candidate)


def synthesize(graph, train, model, log, banned):
    # Generate a prefix program one predicate at a time. Infer leaves from pure groups.
    def grow(rows, path):
        goals = {r['goal'] for r in rows}
        if len(goals) == 1:
            return next(iter(goals))
        features = [f for f in QUESTIONS if len({r['facts'][f] for r in rows}) == 2]
        require(features, 'ambiguous feedback')
        prompt = ['Choose the most useful general split for a graph of quality risks.',
                  'Path: '+str(path), 'Training observations:']
        for r in rows[-6:]:
            prompt.append(' '.join(f for f in QUESTIONS if r['facts'][f])+' -> '+r['goal'])
        prompt.append('Avoid failed root predicates: '+', '.join(banned))
        options = dict(zip('ABCDE', features))
        prompt.extend(k+'. '+QUESTIONS[f] for k, f in options.items())
        text = '\n'.join(prompt)
        if len(options) == 1:
            scores = {'A': 0.0}
        else:
            _, scores = model.choose(text, ''.join(options))
        allowed = [k for k, f in options.items() if path or f not in banned]
        require(allowed, 'no novel split')
        f = options[max(allowed, key=scores.get)]
        log.append(dict(prompt=fingerprint(text), options=options, scores=scores, selected=f))
        return [f, *[grow([r for r in rows if r['facts'][f] == flag], path+[(f, flag)])
                     for flag in (True, False)]]

    tree = grow(train, [])
    if not any(not r['facts']['paired'] for r in train):
        tree = ['paired', tree, 'reconcile']
    return compile_tree(graph, tree)
