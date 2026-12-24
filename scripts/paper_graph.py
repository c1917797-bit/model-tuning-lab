"""Offline Paper-to-Ascend guide. No commands from records are executed."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from pg.graph_refiner import contrast, evaluate, propose
from pg.history import cases, history
from pg.next_action import advise
from pg.procedural_graph import load, require
from pg.trajectory_recorder import begin, record, write


def read(path):
    return json.loads(path.read_text('utf8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('replay')
    init = commands.add_parser('start')
    init.add_argument('task')
    init.add_argument('scope')
    init.add_argument('output', type=Path)
    show = commands.add_parser('next')
    show.add_argument('input', type=Path)
    step = commands.add_parser('step')
    step.add_argument('input', type=Path)
    step.add_argument('outcome')
    step.add_argument('scope')
    step.add_argument('evidence')
    step.add_argument('output', type=Path)
    refine = commands.add_parser('refine')
    for key in ('success', 'failure', 'validation', 'memory', 'output'):
        refine.add_argument(key, type=Path)
    args = parser.parse_args()
    graph = load()
    if args.command == 'replay':
        results = evaluate(graph, cases())
        print(json.dumps(dict(archive=history.archive.HISTORY, decisions=results)))
        require(all(results.values()), 'historical routing regression')
        return
    if args.command == 'refine':
        edit = contrast(graph, read(args.success), read(args.failure))
        checks = cases()
        extra = read(args.validation)
        require(extra and not set(extra).intersection(checks), 'independent cases required')
        for label, (node, outcome, expected) in extra.items():
            require(outcome in graph['nodes'][node]['edges'] and expected in graph['nodes'],
                    'invalid reviewed case')
        result = propose(graph, edit, {**checks, **extra}, args.memory)
        if 'candidate' in result:
            write(args.output, result.pop('candidate'))
        print(json.dumps(result))
        return
    if args.command == 'start':
        trace = begin(graph, args.task, args.scope)
    else:
        trace = read(args.input)
    if args.command == 'step':
        trace = record(graph, trace, args.outcome, args.scope, args.evidence)
    response = advise(graph, trace)
    if args.command != 'next':
        write(args.output, trace)
    print(json.dumps(response, ensure_ascii=False))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, TypeError, IndexError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f'FAIL: {exc}')
