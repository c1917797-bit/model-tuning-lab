from .state_locator import locate


def advise(graph, trace):
    current = locate(graph, trace)
    node = graph['nodes'][current]
    return dict(node=current, skill=node['skill'], action=node['action'],
                transitions=node['edges'], terminal=not node['edges'],
                authorized_to_run=False, deployment=False)
