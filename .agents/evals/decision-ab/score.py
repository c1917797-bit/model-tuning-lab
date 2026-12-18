"""Audit a completed round. No model calls or inferred grading."""
import json
import re
import sys
from pathlib import Path

IDS = [d + str(i) for d in 'BE' for i in range(1, 5)]


def score(folder):
    def read(name):
        return (folder / name).read_text(encoding='utf8')
    mapping = json.loads(read('map.json'))
    grades = json.loads(read('grades.json'))
    if set(mapping) != {'before','after'} or set(grades) != {'K','M'}:
        raise ValueError('expected two arms')
    labels = [mapping[role]['label'] for role in ('before','after')]
    if set(labels) != set(grades):
        raise ValueError('invalid blind mapping')
    ticket_file = folder / 'tickets.txt'
    if not ticket_file.exists():
        ticket_file = folder.parent / 'tickets.txt'
    ids = re.findall(r'^([BE][0-9]+)[.]? ', ticket_file.read_text(encoding='utf8'), re.M) if ticket_file.exists() else IDS
    if not ids or len(ids) != len(set(ids)) or {i[0] for i in ids} != set('BE'):
        raise ValueError('invalid ticket IDs')
    totals = []
    for label in labels:
        lines = read(label+'.txt').strip().splitlines()
        if [line.split(' ')[0] for line in lines] != ids or set(grades[label]) != set(ids):
            raise ValueError('missing or unordered answer or missing grades')
        result = {}
        for case in ids:
            bits, why = grades[label][case]
            if not re.fullmatch('[01]{4}', bits) or ('0' in bits and not why.strip()):
                raise ValueError(label + case + ': invalid bits or unexplained miss')
            result[case] = bits.count('1')
        for domain in 'BE':
            result[domain] = sum(result[i] for i in ids if i.startswith(domain))
        result['total'] = result['B'] + result['E']
        totals.append(result)
    a, b = totals
    delta = b['total'] - a['total']
    guards = [i for i in ('B','E','B3') if i in a]
    if delta > 0 and all(b[i] >= a[i] for i in guards):
        verdict = 'directional improvement'
    elif delta < 0:
        verdict = 'decline'
    elif delta == 0 and all(a[i] == b[i] for i in guards):
        verdict = 'tie'
    else:
        verdict = 'tradeoff'
    return dict(before=a, after=b, delta=delta, verdict=verdict)


if __name__ == '__main__':
    print(json.dumps(score(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent),indent=2))
