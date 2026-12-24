"""Contrast reviewed decisions. Propose a single edge repair, never install it."""
from copy import deepcopy

from .procedural_graph import fingerprint, require, validate
from .rejection_memory import recall, remember
from .state_locator import locate


def contrast(graph, success, failure):
    # Success/failure refers to the decision, not to the result of the experiment.
    for sample in (success, failure):
        locate(graph, sample['trace'])
        require(sample['review'].strip(), 'review evidence required')
    require(success['correct'] is True and failure['correct'] is False, 'need contrasting decisions')
    a, b = (s['trace']['events'][-1] for s in (success, failure))
    require(a['node'] == b['node'] and a['outcome'] == b['outcome'], 'unmatched context')
    require(success['trace']['scope'] == failure['trace']['scope'], 'mixed scope')
    require(success['taken'] != failure['taken'] and failure['taken'] == b['next'], 'no repair')
    return dict(node=a['node'], outcome=a['outcome'], target=success['taken'])


def evaluate(graph, cases):
    return {name: graph['nodes'][node]['edges'].get(outcome) == expected
            for name, (node, outcome, expected) in cases.items()}


def propose(graph, edit, cases, memory):
    require(set(edit) == {'node', 'outcome', 'target'} and cases, 'invalid edit or empty validation')
    old = recall(memory, graph, edit)
    if old:
        return dict(status='remembered', reason=old['reason'])
    candidate = deepcopy(graph)
    try:
        edges = candidate['nodes'][edit['node']]['edges']
        require(edit['outcome'] in edges, 'unknown outcome')
        require(edit['target'] in ('reconcile', 'qualify', 'risk', 'stop_scale', 'restore'),
                'only conservative redirects may be proposed')
        edges[edit['outcome']] = edit['target']
        validate(candidate)
        before, after = (evaluate(g, cases) for g in (graph, candidate))
        lost = [k for k in before if before[k] and not after[k]]
        require(not lost, f'regression {lost}')
        require(sum(after.values()) > sum(before.values()), 'no demonstrated gain')
    except (ValueError, KeyError) as exc:
        remember(memory, graph, edit, str(exc))
        return dict(status='rejected', reason=str(exc))
    return dict(status='review_required', base=fingerprint(graph), edit=edit,
                before=sum(before.values()), after=sum(after.values()), candidate=candidate)
