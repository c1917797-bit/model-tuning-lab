"""Read existing device evidence only. No runtime, card access or new experiments."""
import hashlib
import json
from pathlib import Path
import re
import sys


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open('rb') as lines:
        for line in lines:
            yield json.loads(line)


def quality(d, project):
    scorer = project / 'historical_protocol/hypic_quality_eval.py'
    require(sha(scorer) == '9c8cf4204964220acd31adc8a3f73332374f123e1b8681a522b33eff33504cc0', 'scorer')
    import runpy
    score = runpy.run_path(str(scorer))['score_case']
    out = {}
    for mode in ('c1', 'full'):
        arms = []
        hashes = []
        for arm in ('native', 'cand'):
            path, = (d / f'quality-graph-{mode}-{arm}').glob('*.jsonl')
            hashes.append(sha(path))
            samples = {}
            for r in rows(path):
                key = (r['index'], r['sample_id'])
                body = r['response_text']
                require(r['ok'] and key not in samples and
                        hashlib.sha256(body.encode()).hexdigest() == r['response_sha256'], f'response {mode} {arm} {len(samples)} {r["ok"]} {key in samples} {len(body)}')
                require(score('gsm8k', body, r['reference']) == (r['prediction'], r['correct']), 'rescore')
                samples[key] = r
            arms.append(samples)
        a, b = arms
        require(a.keys() == b.keys() and len(a) == 1319 and
                all(a[k]['reference'] == b[k]['reference'] for k in a), 'pair')
        out[mode] = dict(correct=[sum(r['correct'] for r in m.values()) for m in arms],
                         identical=sum(a[k]['response_sha256'] == b[k]['response_sha256'] for k in a),
                         sha256=hashes)

    q = d / 'hypic-task-quality-graph-full-v1.KmvFvzuo'
    require((q / 'exit_code').read_text().strip() == '0', 'exit')
    manifest = d / 'task_manifest_gsm8k_full_1024.json'
    result = json.loads((d / 'task_quality_graph_result.json').read_bytes())
    require(sha(manifest) == result['manifest_sha256'] ==
            '1cfa08f53107fb39d3e2016cb8784de36235169f42851f2853cf9b04d6de21ac', 'manifest')
    cases = {c['id']: c for c in json.loads(manifest.read_bytes())['cases']}
    requests = {}
    totals = [0, 0]
    gains = losses = 0
    scored = q / 'scored-task-rows.jsonl'
    for r in rows(scored):
        c = cases.pop(r['id'])
        for key in ('manifest_sha256', 'protocol_sha256', 'source_sha256'):
            require(r[key] == result[key], key)
        for key in ('prompt_token_ids_sha256', 'segment_sha256'):
            require(c[key] == r[key], key)
        for i, arm in enumerate(('native', 'candidate')):
            m = re.search(r'#### (-?[0-9.,]+)', r[arm]['text'])
            correct = (m.group(1).replace(',', '').strip() if m else None) == c['expected']
            require(correct == r[arm + '_correct'], 'task score')
            totals[i] += correct
        gains += r['candidate_correct'] and not r['native_correct']
        losses += r['native_correct'] and not r['candidate_correct']
        requests[r['candidate']['request_id']] = c['segment_sha256']
    require(not cases and len(requests) == 1319, 'task coverage')
    proof = json.loads((q / 'native-graph-replay-proof.json').read_bytes())
    pids = proof['serving_pids_by_rank']
    hits = {key: set() for key in requests}
    receipt = q / 'task-receipts.jsonl'
    digest = hashlib.sha256()
    controls = 0
    with receipt.open('rb') as stream:
        for line in stream:
            digest.update(line)
            r = json.loads(line)
            key = r['request_id']
            if key not in hits:
                controls += 1
                continue
            rank, layer = r['rank'], r['layer']
            require(rank in range(4) and layer in range(64) and (rank, layer) not in hits[key], 'slot')
            require(r['serving_pid'] == pids[str(rank)] and r['physical_npu'] == rank + 2, 'worker')
            require(r['source_sha256'] == result['source_sha256'] and
                    r['segment_sha256'] == requests[key], 'source/segment')
            require(r['hit'] and r['written'] and r['decode_handoff'], 'activation')
            for left, right in [('cache_write', 'cache_write_readback'), ('decode_handoff', 'decode_readback')]:
                require(r[left + '_sha256'] and r[left + '_sha256'] == r[right + '_sha256'], left)
            hits[key].add((rank, layer))
    require(digest.hexdigest() == result['receipt_sha256'] and
            all(len(x) == 256 for x in hits.values()), 'receipt')
    out['hot'] = dict(correct=totals, gains=gains, losses=losses, controls=controls,
                      joined=sum(map(len, hits.values())), sha256=[sha(scored), digest.hexdigest()])
    return out

def performance(d):
    out = {}
    for mode, name in [('sync', 'hypic-native-decode-graph-three-pairs-g1.Xc1q7Qi4'),
                       ('async', 'hypic-graph-async-three-pairs-v1.orDrlR2X')]:
        root = d / name
        summary = root / 'screen-repeated-summary.json'
        data = json.loads(summary.read_bytes())
        pairs = []
        for i in range(3):
            path = root / f'pair-{i}'
            report = json.loads((path / 'screen-comparison.json').read_bytes())
            require(report == data['pairs'][i], 'comparison')
            rates, hashes = [], []
            for arm in ('native', 'candidate'):
                file = path / f'screen-{arm}-rows.jsonl'
                batch = list(rows(file))
                require(len(batch) == len({r['request_id'] for r in batch}) == 40, 'ID')
                require(all(len(r['tokens']) == 1024 and r['start'] <= r['first_token'] <=
                            r['last_token'] <= r['done'] for r in batch), 'timing')
                rate = 40960 / (max(r['done'] for r in batch) - min(r['start'] for r in batch))
                require(abs(rate - report['hot'][arm]['output_tokens_per_second']) < 0.001, 'rate')
                rates.append(rate)
                hashes.append(sha(file))
            pairs.append(dict(tps=rates, sha256=hashes))
        change = sum((p['tps'][1] / p['tps'][0] - 1) * 100 for p in pairs) / 3
        require(abs(change - data['mean_throughput_change_pct']) < 0.001, 'gain')
        out[mode] = dict(pairs=pairs, mean_pct=change, summary=sha(summary))
    return out

RECORD = (Path(__file__).resolve().parents[1] /
          '.agents/workstreams/device-evidence-20261219/receipt.json')


def verify(data):
    q = data['quality']
    hot = q['hot']
    require(hot['joined'] == 1319 * 4 * 64 and
            hot['correct'][1] - hot['correct'][0] == hot['gains'] - hot['losses'], 'hot coverage')
    require(q['c1']['identical'] == 1319 and q['full']['correct'][1] < q['full']['correct'][0],
            'concurrency control')
    for mode in ('sync', 'async'):
        trial = data['performance'][mode]
        pairs = trial['pairs']
        require(len(pairs) == 3, 'three pairs')
        gain = sum((p['tps'][1] / p['tps'][0] - 1) * 100 for p in pairs) / 3
        require(abs(gain - trial['mean_pct']) < 1e-8, 'gain')
    reload = data['reload']
    require(reload['diagnostic_only'] and not reload['formal_accepted'] and
            not reload['full_token_match'] and not reload['state_readback'] and
            reload['ranks'] == 4 and reload['verified_hits_per_rank'] == 2, 'diagnostic scope')
    require(hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() ==
            '24e42ba0f76ba64531e2e70eaab28e89ecdcc97d16d65ab08c55f4b40c073940', 'receipt drift')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='December 15 raw directory')
    parser.add_argument('--project', type=Path, help='pinned December project')
    parser.add_argument('--reload-json', type=Path, help='independent reload audit JSON')
    args = parser.parse_args()
    data = json.loads(RECORD.read_bytes())
    verify(data)
    if args.archive or args.project:
        if not (args.archive and args.project):
            parser.error('pass both --archive and --project')
        require(quality(args.archive, args.project) == data['quality'], 'quality drift')
        require(performance(args.archive) == data['performance'], 'performance drift')
    if args.reload_json:
        require(json.loads(args.reload_json.read_bytes()) == data['reload'], 'reload drift')
    print(json.dumps(dict(receipt_verified=True, raw_dec15_checked=bool(args.archive),
                          reload_compared=bool(args.reload_json), deployment_approved=False)))
