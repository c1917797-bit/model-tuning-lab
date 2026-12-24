"""Local event journal for one continuous task. No device access."""
import argparse
import json
from pathlib import Path
import time
from skill_evolution import check, digest, metrics


def measure(events):
    start, *middle, end = events
    check(start['event'] == 'start' and end['event'] in ('first-pass', 'not-first-pass'), 'incomplete')
    previous = start['ns']
    result = dict(workload_sha256=start['workload'], skill_sha256=start['skill'],
                  evidence_sha256=end['evidence'], repeat_runs=0, interventions=0,
                  failure_recurrences=0, first_pass=int(end['event'] == 'first-pass'),
                  baseline_reused=0, npu_seconds=0)
    active = None
    for row in middle + [end]:
        stamp = row['ns']
        check(stamp >= previous, 'clock reversal')
        previous = stamp
        key = row['event']
        if key == 'allocate':
            check(active is None and type(row['cards']) is int and row['cards'] > 0, 'allocation')
            active = (stamp, row['cards'])
        elif key == 'release':
            check(active is not None, 'release')
            result['npu_seconds'] += (stamp-active[0])*active[1]/1e9
            active = None
        elif row is not end:
            check(key in ('repeat_runs', 'interventions', 'failure_recurrences', 'baseline_reused'), 'event')
            result[key] += 1
    check(active is None and result['baseline_reused'] <= 1, 'open allocation or duplicate reuse')
    result['elapsed_s'] = (previous-start['ns'])/1e9
    return result


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('journal', type=Path)
    parser.add_argument('event', choices=['start', 'allocate', 'release', 'repeat_runs',
                        'interventions', 'failure_recurrences', 'baseline_reused',
                        'first-pass', 'not-first-pass', 'pair'])
    parser.add_argument('--cards', type=int)
    for arg in ('workload', 'skill', 'evidence', 'before'):
        parser.add_argument('--'+arg, type=Path)
    a = parser.parse_args()
    row = dict(event=a.event, ns=time.time_ns())
    if a.event == 'start':
        check(a.workload and a.skill, 'need workload and skill files')
        row.update(workload=digest(a.workload), skill=digest(a.skill))
        mode = 'x'
    else:
        events = read(a.journal)
        if a.event == 'pair':
            check(a.before, 'need --before journal')
            pairs = [dict(before=measure(read(a.before)), after=measure(events))]
            metrics(pairs)
            print(json.dumps(pairs))
            return
        check(events[-1]['event'] not in ('first-pass', 'not-first-pass'), 'closed')
        if a.event == 'allocate':
            row['cards'] = a.cards
        if a.event in ('first-pass', 'not-first-pass'):
            check(a.evidence, 'need evidence file')
            row['evidence'] = digest(a.evidence)
            print(json.dumps(measure(events + [row])))
        mode = 'a'
    with a.journal.open(mode, encoding='utf8') as stream:
        stream.write(json.dumps(row) + '\n')


if __name__ == '__main__':
    main()
