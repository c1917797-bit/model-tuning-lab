"""Verify the frozen pilot, with optional raw archives supplied as arguments."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import tarfile

ROOT = Path(__file__).resolve().parent


def read_pairs(paths):
    data = {}
    for path in paths:
        with tarfile.open(path) as archive:
            for entry in archive:
                if entry.name in data or not entry.isfile():
                    raise ValueError(entry.name)
                data[entry.name] = json.load(archive.extractfile(entry))
    return data


def check(r, raw, root=ROOT):
    name = r['name']
    code = (root/(name[:3]+'.py')).read_bytes().replace(b'\r\n',b'\n')
    assert hashlib.sha256(code).hexdigest()==r['sha'],name
    sizes = [8,64,256] if r['final'] else [16,128]
    assert [a[0] for a in r['checks']]==sizes==[a[0] for a in r['rows']]
    ok = all(n==hits and len(es)==2 and all(0<=e<=.003 for e in es)
             for n,es,hits in r['checks'])
    ratios = []
    for n,a,b in r['rows']:
        if raw is not None:
            pairs = raw.pop('{}-{}-{}.json'.format(name,r['final'],n))
            assert len(pairs)==(80 if r['final'] else 40)
            assert all(len(p)==2 and min(p)>0 for p in pairs)
            for vec,stats in zip(zip(*pairs),(a,b)):
                assert [round(statistics.median(vec),3),sorted(vec)[math.ceil(.95*len(vec))-1]]==stats
        ratios.append(a[0]/b[0])
        ok &= b[1]<=a[1]*1.10
    s = math.prod(ratios)**(1/len(ratios))
    assert math.isclose(s,r['ratio'])
    assert r['passed']==(ok and s>=1.05 and 0<r['seconds']<=45)


def report(data,raw=None,root=ROOT):
    if not __debug__:
        raise RuntimeError('run without -O')
    runs = data['runs']
    for k,r in runs.items():
        assert k==r['name']+('!' if r['final'] else '')
        check(r,raw,root)
    assert not raw
    for label in ('before','after'):
        rows = []
        for i in data.get('rounds','123'):
            arm, = [a for a in data['versions'] if a[1]==i and data['versions'][a]==label]
            dev = sorted(k for k in data['author_upper_s'] if k.startswith(arm))
            assert dev==[arm+str(j+1) for j in range(len(dev))] and 1<=len(dev)<=3
            assert all(0<data['author_upper_s'][k]<=90 for k in dev)
            pick = data['selected'][arm]
            assert pick in dev and runs[pick]['passed']
            final = [runs[pick+'!'],runs[pick+'r!']]
            gain = 100*(1-1/statistics.geometric_mean(r['ratio'] for r in final))
            accepted = all(r['passed'] for r in final)
            cost = sum(runs[k]['seconds'] for k in dev)
            warm = sum(runs[k+'w']['seconds'] for k in dev)
            judge = sum(r['seconds'] for r in final)
            rows.append((len(dev),cost,warm,judge,gain if accepted else 0))
            print(label,pick,'first',next(k for k in dev if runs[k]['passed']),
                  'pass',accepted,'gain',round(gain,3),'cost',round(cost,3),'warm',round(warm,3))
        count,cost,warm,judge,credit = map(sum,zip(*rows))
        print(label,'attempts / search / warm / judge / mean credited pp / pp per card-s / warm pp per card-s')
        print(*(round(x,4) for x in (count,cost,warm,judge,credit/len(rows),credit/cost,credit/warm)))


if __name__=='__main__':
    report(json.loads((ROOT/'pilot.json').read_text()),read_pairs(sys.argv[1:]) if sys.argv[1:] else None)
