"""Offline lesson extraction, preflight, paired evaluation and guarded skill recovery."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import unicodedata

from check_skill_registry import mapping

ROOT = Path(__file__).resolve().parents[1]
POLICY = '.agents/evolution.json'
TERMINAL = {'accepted', 'rejected', 'failed', 'inconclusive'}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def digest(path):
    return hashlib.sha256(path.read_text(encoding='utf8').encode()).hexdigest()


def extract(root):
    """Keep proposals separate from approved advice. Never execute recorded commands."""
    found = {}
    for path in sorted((root / '.agents/experiments').glob('exp-*.yaml')):
        x = mapping(path.read_text(encoding='utf8'), path.name)
        key = x['id']
        check(key == path.stem and key not in found, f'invalid experiment id {key}')
        decision = x.get('decision')
        if decision in (None, '', 'pending') and x.get('status') not in ('failed', 'completed'):
            continue
        outcome = decision if decision in TERMINAL else 'review'
        found[key] = dict(outcome=outcome, scope=x.get('scope') or x.get('objective'),
                          reason=x.get('decision_reason') or x.get('limits') or decision,
                          next_action=x.get('next_loop') or x.get('rollback'),
                          evidence=bool(x.get('evidence') or x.get('artifacts') or x.get('results')),
                          source=path.relative_to(root).as_posix(), sha256=digest(path))
    return found


def audit(root, rules, today):
    registry = mapping((root / '.agents/skills.registry.yaml').read_text(encoding='utf8'), 'registry')
    active, triggers = {}, {}
    for item in registry['skills']:
        if item['status'] in ('retired', 'deprecated'):
            continue
        name = item['id']
        active[name] = root / item['path'] / 'SKILL.md'
        for trigger in item['triggers']:
            key = norm(trigger)
            check(key not in triggers, f'duplicate trigger {key}: {triggers.get(key)}, {name}')
            triggers[key] = name
    seen, signatures = set(), set()
    for r in rules:
        key = r['id']
        check(key not in seen and r['skill'] in active, f'duplicate or inactive: {key}')
        seen.add(key)
        check(dt.date.fromisoformat(r['review_by']) >= today, f'review overdue: {key}')
        check(r['action'].strip() and r['scope'].strip(), f'incomplete: {key}')
        check(r['effect'] in ('warn', 'block'), f'bad effect: {key}')
        check(digest(active[r['skill']]) == r['skill_sha256'], f'skill changed: {key}')
        src = (root / r['source']).resolve()
        check(src.is_relative_to(root.resolve()) and src.is_file() and
              digest(src) == r['sha256'], f'evidence drift: {key}')
        check(r['terms'] and all(norm(t) for t in r['terms']), f'empty trigger: {key}')
        if r['effect'] == 'block':
            check(r['when'] and all(norm(t) for t in r['when']), f'missing guard: {key}')
        for term in r['terms']:
            sig = (norm(term), norm(r['claim']))
            check(sig not in signatures, f'conflicting or redundant advice: {sig}')
            signatures.add(sig)
    return len(active)


def _in_scope(term, query):
    # Experiment IDs include hyphens. A successor such as exp-...-v2
    # needs a fresh review even when the previous rule is still relevant.
    term = norm(term)
    chars = r'a-z0-9_-' if term.startswith('exp-') else r'a-z0-9'
    return re.search(r'(?<![' + chars + '])' + re.escape(term) + r'(?![' + chars + '])', query)


def match(rules, task, claim=''):
    query = norm(task)
    matches = []
    for r in rules:
        if any(norm(term) in query for term in r['terms']):
            # An explicit experiment ID takes precedence over its short
            # alias. A successor containing that alias needs its own review.
            ids = [t for t in r['when'] if norm(t).startswith('exp-')]
            guards = ids if any(norm(t) in query for t in ids) else r['when']
            applicable = any(_in_scope(t, query) for t in guards)
            stop = applicable and r['effect'] == 'block' and norm(claim) == norm(r['claim'])
            matches.append(dict(id=r['id'], scope=r['scope'], skill=r['skill'], blocked=stop,
                                action=r['action'], when=r['when'], claim=r['claim'], source=r['source']))
    return matches


def evaluate(rules, cases):
    result = {}
    for c in cases:
        key = c['task'], c['claim']
        check(key not in result, 'duplicate evaluation')
        hits = match(rules, *key)
        actual = sorted(r['id'] for r in hits)
        result[key] = actual == sorted(c['expect']) and any(r['blocked'] for r in hits) == c['stop']
    check(result, 'no evaluations')
    return result


def compare(before, after, cases):
    old, new = (evaluate(r, cases) for r in (before, after))
    return dict(total=len(old), before=sum(old.values()), after=sum(new.values()),
                fixed=[k for k in old if new[k] and not old[k]],
                regressed=[k for k in old if old[k] and not new[k]],
                missed=[k for k in new if not new[k]])


def metrics(pairs):
    """Compare actual observations only for unique, matched workloads."""
    names = ('elapsed_s', 'npu_seconds', 'repeat_runs', 'interventions', 'failure_recurrences',
             'first_pass', 'baseline_reused')
    seen = set()
    receipts = set()
    regressions = {k: [] for k in names}
    totals = {k: [0, 0] for k in names}
    check(pairs, 'missing measurements')
    for pair in pairs:
        a, b = pair['before'], pair['after']
        key = a['workload_sha256']
        check(re.fullmatch('[0-9a-f]{64}', key) and key == b['workload_sha256'] and
              key not in seen, 'unmatched or duplicate workload')
        seen.add(key)
        check(a['skill_sha256'] != b['skill_sha256'], 'same revision')
        for i, row in enumerate((a, b)):
            for field in ('skill_sha256', 'evidence_sha256'):
                check(re.fullmatch('[0-9a-f]{64}', row[field]), field)
            check(a['evidence_sha256'] != b['evidence_sha256'], 'same run')
            check(row['evidence_sha256'] not in receipts, 'reused evidence')
            receipts.add(row['evidence_sha256'])
            for k in names:
                v = row[k]
                check(type(v) in (float, int) and 0 <= v < float('inf'), k)
                if k not in names[:2]:
                    check(type(v) is int and (k not in names[-2:] or v <= 1), k)
                totals[k][i] += v
                if i and (v < a[k] if k in names[-2:] else v > a[k]):
                    regressions[k].append(key)
    return {k: dict(before_mean=a/len(seen), after_mean=b/len(seen),
                    delta_mean=(b-a)/len(seen), regressed_workloads=regressions[k]) for k, (a, b) in totals.items()}


def git(root, *args):
    return subprocess.check_output(['git', *args], cwd=root, text=True).strip()


def recover(root, revision, apply=False, runner=subprocess.run):
    """Reverse a reviewed skill-only checkpoint. Never reset history or push."""
    check(re.fullmatch('[0-9a-f]{40}', revision), 'full commit required')
    check(git(root, 'branch', '--show-current').startswith(('codex/', 'work/')), 'use a task branch')
    check(not git(root, 'status', '--porcelain'), 'dirty worktree')
    check(len(git(root, 'rev-list', '--parents', '-1', revision).split()) == 2, 'single parent required')
    git(root, 'merge-base', '--is-ancestor', revision, 'HEAD')
    paths = git(root, 'diff', '--name-only', revision + '^', revision).splitlines()
    check(paths and all(p == POLICY or re.fullmatch(r'\.agents/skills/[a-z0-9-]+/SKILL\.md', p)
                        for p in paths), 'mixed change: isolate a reviewed fix')
    check(not git(root, 'diff', '--name-only', revision, 'HEAD', '--', *paths), 'newer edits')
    check(not git(root, 'diff', '--name-only', '--diff-filter=ADRT', revision+'^', revision),
          'modifications only')
    if apply:
        git(root, 'restore', '--source='+revision+'^', '--worktree', '--', *paths)
        try:
            runner([sys.executable, '-B', 'scripts/verify_main.py'], cwd=root, check=True)
        except BaseException:
            git(root, 'restore', '--source=HEAD', '--worktree', '--', *paths)
            raise
    return dict(paths=paths, restore_from=revision+'^', applied=apply)


def retained_cases(prior, cases):
    check(all(c in cases for c in prior['cases']), 'prior cases changed or removed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task')
    parser.add_argument('--claim', default='')
    parser.add_argument('--pairs', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--before', type=Path)
    group.add_argument('--base-commit')
    parser.add_argument('--recover')
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    if args.recover:
        print(json.dumps(recover(ROOT, args.recover, args.apply)))
        return 0
    check(not args.apply and (not args.claim or args.task), 'missing --recover or --task')
    data = mapping((ROOT / POLICY).read_text(encoding='utf8'), POLICY)
    rules = data['rules']
    count = audit(ROOT, rules, dt.date.today())
    proposals = extract(ROOT)
    cases = data['cases']
    prior = None
    if args.base_commit:
        check(re.fullmatch('[0-9a-f]{40}', args.base_commit), 'full base commit required')
        content = subprocess.check_output(['git', 'show', args.base_commit + ':' + POLICY], cwd=ROOT)
        prior = mapping(content.decode('utf8'), POLICY)
    elif args.before:
        prior = mapping(args.before.read_text(encoding='utf8'), str(args.before))
    if prior is not None:
        retained_cases(prior, cases)
    before = prior['rules'] if prior is not None else []
    report = compare(before, rules, cases)
    hits = match(rules, args.task or '', args.claim)
    result = dict(skills=count, proposals=proposals, preflight=hits, routing=report,
                  measured=metrics(json.loads(args.pairs.read_text(encoding='utf8'))) if args.pairs else None)
    if args.json or args.task or args.pairs:
        print(json.dumps(result if not args.task else hits, ensure_ascii=False, indent=2, default=str))
    else:
        for key, proposal in proposals.items():
            print(f"{key} [{proposal['outcome']}] -> review {proposal['source']}")
        print(f"{count} skills, {len(proposals)} candidates, routing {report['after']}/{report['total']}")
    check(not report['missed'], f"routing regressions: {report['missed']}")
    return 2 if any(h['blocked'] for h in hits) else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f'FAIL: {exc}')
