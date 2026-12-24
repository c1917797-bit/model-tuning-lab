"""Persist one refusal per graph and proposed edit, across CLI calls."""
import json
from .procedural_graph import fingerprint, require
from .trajectory_recorder import write


def key(graph, edit):
    return fingerprint([graph, edit])


def recall(directory, graph, edit):
    name = key(graph, edit)
    path = directory / (name + '.json')
    if not path.exists():
        return None
    data = json.loads(path.read_text('utf8'))
    require(data['key'] == name and data['edit'] == edit, 'corrupt rejection')
    return data


def remember(directory, graph, edit, reason):
    directory.mkdir(parents=True, exist_ok=True)
    name = key(graph, edit)
    write(directory / (name + '.json'), dict(key=name, edit=edit, reason=reason))
