"""Every update writes a new snapshot. Never overwrite the original."""
import json
from .procedural_graph import fingerprint, require
from .state_locator import locate


def begin(graph, task, scope):
    require(task.strip() and scope.strip(), 'task and immutable scope required')
    key = fingerprint(graph)
    return dict(task=task, scope=scope, graph=key, events=[], head=fingerprint([key, task, scope]))


def record(graph, trace, outcome, scope, evidence):
    node = locate(graph, trace)
    target = graph['nodes'][node]['edges'].get(outcome)
    require(target and evidence.strip() and scope == trace['scope'], 'invalid evidence or outcome')
    event = dict(node=node, outcome=outcome, scope=scope, evidence=evidence,
                 previous=trace['head'], next=target)
    return dict(trace, events=trace['events'] + [event], head=fingerprint(event))


def write(path, data):
    with path.open('x', encoding='utf8') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
