"""Recompute paired metrics from a run summary and optionally raw timing archive."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import tarfile


def audit(root, archive=None):
    data = json.loads((root/'pilot.json').read_text())
    runs = {}
    for r in data['runs']:
        key = r['name'] + ('!' if r['final'] else '')
        if key in runs:
            raise ValueError('duplicate trial')
        runs[key] = r
        name = r['name'].removeprefix('warm').removeprefix('repeat')
        code = (root/(name+'.py')).read_bytes().replace(b'\r\n',b'\n')
        if hashlib.sha256(code).hexdigest()!=r['sha']:
            raise ValueError('source mismatch '+name)
        sizes = [8,64,256] if r['final'] else [16,128]
        if [c[0] for c in r['checks']]!=sizes or [x[0] for x in r['rows']]!=sizes:
            raise ValueError('missing shape')
        good = all(hits==n and len(es)==2 and all(0<=e<=.003 for e in es)
                   for n,es,hits in r['checks'])
        ratios = []
        for n,a,b in r['rows']:
            if archive:
                path = '{}-{}-{}.json'.format(r['name'],r['final'],n)
                pairs = json.load(archive.extractfile(path))
                if len(pairs)!=(80 if r['final'] else 40) or any(len(p)!=2 for p in pairs):
                    raise ValueError('bad pair count')
                for vector,values in zip(zip(*pairs),(a,b)):
                    if [round(statistics.median(vector),3),sorted(vector)[math.ceil(.95*len(vector))-1]]!=values:
                        raise ValueError('timing mismatch '+path)
            ratios.append(a[0]/b[0])
            good &= b[1]<=1.1*a[1]
        ratio = math.prod(ratios)**(1/len(ratios))
        if not math.isclose(ratio,r['ratio']) or r['passed']!=(good and ratio>=1.05 and 0<r['seconds']<=30):
            raise ValueError('gate mismatch '+key)
    for arm,pick in data['selected'].items():
        dev = [k for k in data['submission_upper_s'] if k.startswith(arm)]
        if len(dev)>2 or any(not 0<data['submission_upper_s'][k]<=90 for k in dev):
            raise ValueError('author budget exceeded')
        if pick not in dev or not runs[pick]['passed']:
            raise ValueError('unqualified pick')
        final = [runs[pick+'!'],runs['repeat'+pick+'!']]
        ratio = statistics.geometric_mean(r['ratio'] for r in final)
        print(arm, 'attempts',len(dev),'dev_s',sum(runs[k]['seconds'] for k in dev),
              'warm_replay_s',sum(runs['warm'+k]['seconds'] for k in dev),
              'judge_s',sum(r['seconds'] for r in final),
              'ratio',round(ratio,5),'latency_drop_pct',round(100*(1-1/ratio),2),
              'accepted',all(r['passed'] for r in final))


if __name__=='__main__':
    root = Path(__file__).resolve().parent
    if len(sys.argv)>1:
        with tarfile.open(sys.argv[1]) as archive:
            audit(root,archive)
    else:
        audit(root)
