from .procedural_graph import fingerprint, require


def locate(graph, trace):
    require(trace['task'].strip() and trace['scope'].strip(), 'empty identity')
    require(trace['graph'] == fingerprint(graph), 'graph changed: review before resuming')
    current = graph['start']
    previous = fingerprint([trace['graph'], trace['task'], trace['scope']])
    for event in trace['events']:
        require(event['previous'] == previous and event['node'] == current, 'broken chain')
        require(event['scope'] == trace['scope'] and event['evidence'].strip(), 'missing or mixed evidence')
        expected = graph['nodes'][current]['edges'].get(event['outcome'])
        require(expected and event['next'] == expected, 'invalid transition')
        previous = fingerprint(event)
        current = expected
    require(previous == trace['head'], 'trace digest mismatch')
    return current
