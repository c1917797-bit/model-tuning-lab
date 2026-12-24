"""End-to-end offline evidence discovery, graph synthesis and gated publication."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from optimize_paper_graph import LocalModel
from pg.gates import learn, paired
from pg.procedural_graph import ROOT, load, require
from pg.promotion import git, promote
from pg.synthesis import history_rows, decide
from pg.trajectory_recorder import write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--records', type=Path, help='JSON array of paired exact-match runs')
    parser.add_argument('--out', type=Path, required=True, help='new directory outside checkout')
    parser.add_argument('--publish', action='store_true', help='publish validated changes to origin/main')
    args = parser.parse_args()
    require(not args.out.resolve().is_relative_to(ROOT.resolve()), 'use external report storage')
    import tempfile
    args.out.mkdir(parents=True, exist_ok=True)
    session = Path(tempfile.mkdtemp(prefix='evolution-', dir=args.out))
    base = git(ROOT, 'rev-parse', 'HEAD')
    graph = load()
    rows = history_rows()
    sources = sorted((ROOT / '.agents/experiments').glob('*.paired.json'))
    if args.records:
        sources.append(args.records)
    for path in sources:
        rows.extend(paired(r) for r in json.loads(path.read_text('utf8')))
    retained, report = learn(graph, rows, LocalModel(args.model), args.out / 'rejections')
    report['base'] = base
    report['routes'] = [decide(retained, r) for r in rows]
    write(session / 'report.json', report)
    write(session / 'retained.json', retained)
    print(json.dumps(dict(session=str(session), **report)), flush=True)
    require(report['status'] != 'rejected', 'no eligible change')
    if args.publish and report['status'] == 'improved':
        head = promote(ROOT, base, retained)
        write(session / 'publication.json', dict(base=base, head=head))
        print(head)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, ImportError, subprocess.CalledProcessError) as exc:
        sys.exit(f'FAIL: {exc}')
