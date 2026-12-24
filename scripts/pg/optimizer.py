"""Training decisions drive proposals. Only the evaluator sees validation labels."""
from copy import deepcopy
import re

from .procedural_graph import fingerprint, require, validate
from .graph_refiner import evaluate
from .rejection_memory import recall, remember

SAFE = ('risk', 'qualify', 'reconcile', 'restore', 'stop_scale')
HOLDOUT = {'dec-v2p2-c16', 'dec-dev5-token-difference'}
HINTS = {'risk': 'preserve quality failure', 'qualify': 'limit claim',
         'reconcile': 'check sources', 'restore': 'check native recovery',
         'stop_scale': 'stop expansion'}


def split(history):
    return ({k: v for k, v in history.items() if k not in HOLDOUT},
            {k: v for k, v in history.items() if k in HOLDOUT})


def extend(graph, history, records):
    train, valid = split(history)
    ids = set(history)
    groups = {}
    for row in records:
        key, group, bucket = row['id'], row['source_sha256'], row['split']
        require(bucket in ('train', 'validation') and key not in ids and
                re.fullmatch('[a-z0-9_-]{1,80}', key), 'invalid or repeated case')
        require(re.fullmatch('[0-9a-f]{64}', group) and groups.setdefault(group, bucket) == bucket,
                'evidence leakage')
        ids.add(key)
        node, outcome, expected = row['node'], row['outcome'], row['expected']
        require(outcome in graph['nodes'][node]['edges'] and
                (expected in graph['nodes'] or expected in {'check_'+s for s in SAFE}), 'unknown decision')
        (train if bucket == 'train' else valid)[key] = (node, outcome, expected)
    return train, valid


def edit_graph(graph, edit):
    """Replace one edge. Insert or prune only an optimizer-owned verification step."""
    copy = deepcopy(graph)
    nodes = copy['nodes']
    node, outcome, target = edit['node'], edit['outcome'], edit['target']
    require(not node.startswith('check_'), 'immutable verification node')
    edges = nodes[node]['edges']
    old = edges[outcome]
    require(old in SAFE or old.startswith('check_'), 'protected transition')
    require(target != old and target.removeprefix('check_') in SAFE, 'invalid target')
    if target.startswith('check_'):
        end = target[6:]
        nodes.setdefault(target, dict(skill=nodes[end]['skill'],
                                      action='Review evidence before proceeding: ' + HINTS[end],
                                      edges={'verified': end, 'unknown': 'reconcile'}))
    edges[outcome] = target
    if old.startswith('check_') and not any(old in v['edges'].values() for v in nodes.values()):
        del nodes[old]
    return validate(copy)


def build_prompt(graph, train, failed, rejected):
    def describe(k):
        n, o, goal = train[k]
        seen = graph['nodes'][n]['edges'][o]
        return f'{n} {o}: chosen {seen}, expected {goal}'
    correct = [describe(k) for k, ok in evaluate(graph, train).items() if ok]
    lines = ['Repair a procedure graph. Select the expected next action for the failed trace.',
             'Correct examples:', *correct[-3:], 'Failed trace:', describe(failed).split(', expected')[0],
             'Rejected choices: ' + (', '.join(rejected) or 'none')]
    n, o, goal = train[failed]
    feedback = {
        'oct-r19-longbench': 'LongBench fell from 227 to 219. Quality failed despite better speed.',
        'oct-r19-gsm8k-alone': 'A single benchmark cannot support a general claim.',
        'oct-canary-59': 'Wrong answer after activation. Do not expand the trial.',
        'oct-uninstall': 'Missing native restart evidence after uninstall.',
        'oct-C3': 'Only one replica, incomplete mechanism.',
        'oct-cpu-binding': 'Component effect only. Do not attribute to HYPIC.',
    }
    lines.append('Feedback: ' + feedback.get(failed, 'Previous decision failed review.'))
    old = graph['nodes'][n]['edges'][o]
    targets = list(SAFE) + ['check_'+v for v in SAFE]
    choices = [v for v in sorted(targets) if v != old and v not in rejected]
    # Only propose edits. Keeping the original is always the evaluator fallback.
    options = dict(zip('ABCDEFGHIJK', choices))
    lines += [f'{letter}. {value} ' + HINTS.get(value, '') for letter, value in options.items()]
    lines.append('Choose the action that best follows feedback. Answer:')
    return '\n'.join(lines), options


def optimize(graph, train, valid, model, directory, rounds=4):
    require(train and valid and not train.keys() & valid.keys(), 'overlap or empty split')
    require(1 <= rounds <= 16, 'invalid budget')
    current = validate(deepcopy(graph))
    memory = directory / 'memory' / fingerprint([train, valid])
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    development = evaluate(current, valid)
    initial = sum(development.values())
    ranked = {}
    for i in range(rounds):
        fit = evaluate(current, train)
        failures = [k for k in fit if not fit[k]]
        if not failures:
            break
        case = failures[i % len(failures)]
        n, o, _ = train[case]
        def change(target):
            return dict(node=n, outcome=o, target=target)
        rejected = [v for t in SAFE for v in (t, 'check_'+t) if recall(memory, current, change(v))]
        prompt, options = build_prompt(current, train, case, rejected)
        key = (fingerprint(current), case, len(rejected) // 4)
        fresh = key not in ranked
        if fresh:
            if len(options) < 2:
                break
            _, logits = model.choose(prompt, ''.join(options))
            ranked[key] = prompt, options, logits
        prompt, options, logits = ranked[key]
        available = [k for k in options if options[k] not in rejected]
        if not available:
            break
        letter = max(available, key=logits.get)
        target = options[letter]
        edit = change(target)
        record = dict(case=case, base=fingerprint(current), edit=edit, prompt=fingerprint(prompt),
                      inference=fresh, choice=letter, options=options, logits=logits, avoided=rejected)
        try:
            trial = edit_graph(current, edit)
            new_fit = evaluate(trial, train)
            require(new_fit[case] and all(new_fit[k] for k in fit if fit[k]), 'training regression')
            scores = evaluate(trial, valid)
            require(all(scores[k] for k in development if development[k]), 'validation regression')
            require(sum(scores.values()) > sum(development.values()), 'no validation gain')
        except ValueError as exc:
            remember(memory, current, edit, str(exc))
            record.update(status='rejected', reason=str(exc))
        else:
            current, development = trial, scores
            record.update(status='retained', graph=fingerprint(current))
        records.append(record)
    summary = dict(initial=initial, final=sum(development.values()), validation=len(valid),
                   train=len(train), remaining=[k for k, ok in evaluate(current, train).items() if not ok],
                   rounds=records, graph=fingerprint(current), original=fingerprint(graph),
                   deployment=False)
    return current, summary
