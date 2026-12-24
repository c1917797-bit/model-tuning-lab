"""Run local constrained graph optimization, never a device experiment."""
import argparse
import json
from pathlib import Path
import sys
import subprocess

from pg.history import cases
from pg.optimizer import extend, optimize
from pg.procedural_graph import fingerprint, load, require
from pg.qwen_cpu import MODEL, QwenCPU
from pg.trajectory_recorder import write


class LocalModel:
    def __init__(self, path):
        self.path = path
        self.model = None

    def choose(self, prompt, labels):
        if self.model is None:
            require(self.path, 'local --model path required for optimization')
            self.model = QwenCPU(self.path)
        return self.model.choose(prompt, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=8)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--records', type=Path)
    group.add_argument('--fault-test', action='store_true')
    args = parser.parse_args()
    graph = load()
    records = json.loads(args.records.read_text('utf8')) if args.records else []
    train, valid = extend(graph, cases(), records)
    if args.fault_test:
        graph['nodes']['quality']['edges']['rejected'] = 'qualify'
    if args.fault_test:
        args.out = args.out / 'fault-test'
    args.out.mkdir(parents=True, exist_ok=True)
    import tempfile
    session = Path(tempfile.mkdtemp(prefix='rounds-', dir=args.out))
    retained, report = optimize(graph, train, valid, LocalModel(args.model), args.out, args.rounds)
    report.update(fault_test=args.fault_test, train_hash=fingerprint(train),
                  validation_hash=fingerprint(valid), model_sha256=MODEL if report['rounds'] else None)
    write(session / 'report.json', report)
    write(session / 'retained.json', retained)
    print(json.dumps(dict(directory=str(session), **report), ensure_ascii=False))
    if args.fault_test:
        require(retained == load() and report['rounds'], 'fault not repaired')
    require(not report['remaining'] and report['final'] == report['validation'], 'unresolved cases')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, ImportError, subprocess.CalledProcessError) as exc:
        sys.exit(f'FAIL: {exc}')
