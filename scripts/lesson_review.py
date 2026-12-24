"""Read-only evidence inventory and review. Never execute commands in records."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

import skill_evolution as e

LEDGER = '.agents/lesson-review.json'


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def inventory(root, decisions):
    items = {}
    for key, entry in e.extract(root).items():
        items[key] = dict(source=entry['source'], outcome=entry['outcome'], sha256=entry['sha256'])
    for key, outcome in decisions.items():
        items[key] = dict(source='scripts/pg/history.py', outcome=outcome[1],
                          sha256=fingerprint([key, outcome]))
    for pattern in ('.agents/workstreams/*/knowledge-proposals.json',
                    '.agents/workstreams/*/integration-evidence.json',
                    'deliveries/*/*/SOURCE.json', 'docs/*EVIDENCE*.md'):
        for path in sorted(root.glob(pattern)):
            name = path.relative_to(root).as_posix()
            e.check(path.resolve().is_relative_to(root.resolve()) and path.is_file(), 'unsafe evidence')
            items[name] = dict(source=name, outcome='review', sha256=e.digest(path))
    return items


def classify(items, ledger, today, skills):
    result = {}
    for key in sorted(items.keys() | ledger.keys()):
        old = ledger.get(key)
        if key in ledger:
            e.check(old['state'] in ('adopted', 'declined', 'retired', 'pending') and
                    old['reason'].strip() and old['skills'] and set(old['skills']) <= skills and
                    re.fullmatch('[a-f0-9]{64}', old['sha256']), 'invalid review: ' + key)
            due = dt.date.fromisoformat(old['review_by']) < today
        if key not in items:
            state = 'missing'
        elif key not in ledger:
            state = 'new'
        elif old['sha256'] != items[key]['sha256']:
            state = 'changed'
        elif due:
            state = 'expired'
        else:
            state = old['state']
        result[key] = state
    for key, row in ledger.items():
        related = row.get('related', [])
        e.check(isinstance(related, list) and len(related) == len(set(related)), 'duplicate evidence')
        for child in related:
            e.check(row['state'] == 'adopted' and ledger.get(child, {}).get('covered_by') == key,
                    'missing evidence backlink: ' + key)
        if 'covered_by' in row:
            parent = ledger.get(row['covered_by'], {})
            e.check(row['state'] == 'declined' and key in parent.get('related', [])
                    and parent['skills'] == row['skills'], 'invalid evidence group: ' + key)
        if result[key] == 'adopted' and any(result[k] != 'declined' for k in related):
            result[key] = 'changed'
    return result


def retain(previous, current):
    e.check(previous.keys() <= current.keys(), 'keep review history, use retired')
    for key, old in previous.items():
        if old != current[key]:
            e.check(current[key].get('previous') == fingerprint(old), 'unlinked review: ' + key)


def review(base=None):
    from pg.history import cases
    root = e.ROOT
    ledger = e.mapping((root / LEDGER).read_text('utf8'), LEDGER)
    if base:
        e.check(re.fullmatch('[0-9a-f]{40}', base), 'invalid base')
        listing = e.git(root, 'ls-tree', '--name-only', base, '--', LEDGER)
        old_rows = {}
        if listing:
            old = subprocess.check_output(['git', 'show', base + ':' + LEDGER], cwd=root)
            old_rows = e.mapping(old.decode(), LEDGER)
            retain(old_rows, ledger)
    items = inventory(root, cases())
    registry = e.mapping((root / '.agents/skills.registry.yaml').read_text('utf8'), 'registry')
    active = {r['id'] for r in registry['skills'] if r['status'] not in ('deprecated', 'retired')}
    states = classify(items, ledger, dt.date.today(), active)
    delta = None
    if base:
        delta = {key: items[key]['outcome'] for key in items if not listing or
                 key not in old_rows or old_rows[key]['sha256'] != items[key]['sha256']}
    return dict(items=items, states=states, ledger=ledger, evidence_delta=delta)


def summary(report):
    labels = dict(new='未登记', pending='待审阅', adopted='已采纳', declined='不采纳',
                  retired='已废弃', changed='内容变更', expired='复审到期', missing='来源缺失')
    states = dict(report['states'])
    labels['linked'] = '合并佐证'
    for k, row in report['ledger'].items():
        if states[k] == 'declined' and 'covered_by' in row:
            states[k] = 'linked'
    lines = ['## 维护者经验巡检', '统计单位为证据条目，同一实验可关联多份材料。', '']
    if report['evidence_delta'] is not None:
        lines.append(f"相对基准台账新增或内容变化 {len(report['evidence_delta'])} 条。首次建账含历史存量。")
    for state, label in labels.items():
        keys = [k for k, v in states.items() if v == state]
        lines.append(f'- {label} {len(keys)}')
        for k in keys:
            safe = re.sub('[^a-zA-Z0-9./_-]', '_', k)
            entry = report['ledger'].get(k, {})
            target = ', '.join(entry.get('skills', []))
            lines.append(f'  - `{safe}` {target}')
    lines += ['', '### 已复核的行动建议']
    for k, v in states.items():
        if v == 'adopted':
            reason = report['ledger'][k]['reason']
            lines.append('- ' + re.sub(r'[^\w ，。%、→.-]', '', reason))
    lines += ['', '### 实际效果']
    if report['metrics'] is None:
        lines.append('没有已登记的配对观测，暂不评分。')
    else:
        clean = sum(not m['regressed_workloads'] for m in report['metrics'].values())
        lines.append(f'所有工况均无退化的指标 {clean}/7。仅统计已配对任务。')
        for name, row in report['metrics'].items():
            lines.append(f"- {name} 均值变化 {row['delta_mean']:.3f}，退化 {len(row['regressed_workloads'])} 项")
    lines.append(f"本次离线证据复核耗时 {report['seconds']:.2f} 秒。此值仅代表巡检自身。")
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base')
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--pairs', type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    report = review(args.base)
    if args.pairs is not None and not args.pairs.is_file():
        parser.error('missing measurements')
    args.pairs = args.pairs or e.ROOT / '.agents/measurements.json'
    report['metrics'] = e.metrics(json.loads(args.pairs.read_bytes())) if args.pairs.exists() else None
    report['seconds'] = time.monotonic() - start
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else summary(report))
    e.check(not {'missing', 'changed', 'expired'}.intersection(report['states'].values()), 'review required')
