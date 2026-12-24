"""Paired evidence ingestion and independent acceptance of generated subgraphs."""
from .synthesis import (ANCHOR, PREFIX, QUESTIONS, LEAVES, observation, strip, decide,
                        synthesize)
from .procedural_graph import fingerprint, require, validate
from .trajectory_recorder import write


def paired(record):
    require(set(record) - {'split'} == {'id', 'scope', 'native', 'candidate'}, 'unexpected input')
    require(isinstance(record['scope'], str) and record['scope'].strip(), 'scope required')
    scores = []
    identities = []
    for arm in ('native', 'candidate'):
        batch = record[arm]
        require(batch and isinstance(batch, list), 'missing samples')
        samples = {}
        for row in batch:
            require(set(row) == {'id', 'prediction', 'reference'} and
                    all(isinstance(v, str) and v.strip() for v in row.values()), 'bad scored sample')
            require(row['id'] not in samples, 'duplicate sample')
            samples[row['id']] = (row['reference'], row['prediction'])
        identities.append({k: v[0] for k, v in samples.items()})
        scores.append(sum(a == b for a, b in samples.values()))
    require(identities[0] == identities[1], 'mismatched references')
    # Deliberately group identical sample populations, independent of order and predictions.
    source = fingerprint(identities[0])
    split = record.get('split', 'validation' if int(source[:8], 16) % 4 == 0 else 'train')
    return observation(record['id'], source, split,
                       *scores, len(identities[0]))


def verify_extension(base, candidate):
    validate(candidate)
    require(strip(candidate) == strip(base), 'protected graph changed')
    nodes = candidate['nodes']
    root = nodes['quality']['edges'][ANCHOR]

    def visit(name, used):
        if name in LEAVES:
            return
        require(name.startswith(PREFIX), 'unsafe destination')
        node = nodes[name]
        f = node['feature']
        require(f in QUESTIONS and f not in used and node['action'] == QUESTIONS[f] and
                node['skill'] == 'ascend-model-quality-evaluation', 'invalid generated predicate')
        require(set(node['edges']) == {'yes', 'no', 'unknown'} and
                node['edges']['unknown'] == 'reconcile', 'missing abstention')
        for k in ('yes', 'no'):
            visit(node['edges'][k], used | {f})

    visit(root, set())
    # All combinations of sign, saturation, ties and missing scores.
    for a in (None, 0, 1, 2):
        for b in (None, 0, 1, 2):
            row = observation('boundary', 'test', 'validation', a, b, 2)
            require(decide(candidate, row) == row['goal'], 'boundary regression')


def score(graph, rows):
    return [decide(graph, r) == r['goal'] for r in rows]


def learn(graph, rows, model, memory=None):
    train = [r for r in rows if r['split'] == 'train']
    valid = [r for r in rows if r['split'] == 'validation']
    require(train and valid and len(train)+len(valid) == len(rows), 'incomplete split')
    require(len({r['id'] for r in rows}) == len(rows), 'duplicate case')
    require(not {r['source'] for r in train} & {r['source'] for r in valid}, 'split leakage')
    before = score(graph, rows)
    report = dict(train=len(train), validation=len(valid), original=fingerprint(graph),
                  before=before, cases=[r['id'] for r in rows], attempts=[], deployment=False)
    if all(before):
        verify_extension(graph, graph)
        report.update(status='unchanged', after=before)
        return graph, report
    key = fingerprint([graph, rows, QUESTIONS])
    path = memory / (key + '.json') if memory else None
    if path and path.is_file():
        prior = json.loads(path.read_text('utf8'))
        require(prior['key'] == key, 'bad memory')
        report.update(status='rejected', after=before, prior=prior['reasons'])
        return graph, report
    banned = []
    for _ in range(len(QUESTIONS)):
        log = []
        try:
            candidate = synthesize(graph, train, model, log, banned)
            verify_extension(graph, candidate)
            after = score(candidate, rows)
            require(all(not a or b for a, b in zip(before, after)), 'case regression')
            require(all(after) and sum(score(candidate, valid)) > sum(score(graph, valid)),
                    'no strict validation gain')
        except ValueError as exc:
            report['attempts'].append(dict(log=log, status='rejected', reason=str(exc)))
            if not log:
                break
            banned.append(log[0]['selected'])
        else:
            report['attempts'].append(dict(log=log, status='retained'))
            report.update(status='improved', after=after, retained=fingerprint(candidate))
            return candidate, report
    report.update(status='rejected', after=before)
    if path and any(a["log"] for a in report["attempts"]):
        memory.mkdir(parents=True, exist_ok=True)
        write(path, dict(key=key, reasons=report['attempts']))
    return graph, report
