"""One temporary worker, serial execution of coordinator-reviewed plugins only."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
import traceback
import torch
import torch_npu
from model import baseline, weights

torch.set_num_threads(1)
torch.npu.set_device(0)
sync = torch.npu.synchronize
clock = time.perf_counter
cpu = weights()
w = tuple(t.to('npu:0') for t in cpu)


def timed(fn, x, state):
    sync()
    start = clock()
    y = fn(x, state)
    sync()
    return y, round((clock()-start)*1e6, 2)


def stats(v):
    return [round(statistics.median(v), 3), sorted(v)[math.ceil(.95*len(v))-1]]


@torch.inference_mode()
def trial(name, final=False):
    sizes = [8, 64, 256] if final else [16, 128]
    rng = torch.Generator().manual_seed((71391 if final else 5012) + int(name[1]))
    inputs = [torch.randn(n, 512, generator=rng).half() for n in sizes]
    refs = [baseline(x.float(), tuple(t.float() for t in cpu)) for x in inputs]
    xs = [x.to('npu:0') for x in inputs]
    code = Path(name+'.py').read_bytes()
    ns = {}
    sync()
    start = clock()
    result = dict(name=name, final=final, sha=hashlib.sha256(code).hexdigest(), rows=[])
    try:
        exec(compile(code, name, 'exec'), ns)
        state = ns['prepare'](w)
        sync()
        result['setup_ms'] = round((clock()-start)*1000,3)
        fn = ns['forward']
        checks = []
        for x, ref in zip(xs, refs):
            a = baseline(x,w)
            b = fn(x,state)
            assert a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
            ac, bc = a.cpu().float(), b.cpu().float()
            err = [float((t-ref).norm()/ref.norm()) for t in (ac,bc)]
            matches = int((ac.argmax(1)==bc.argmax(1)).sum())
            checks.append([len(x),err,matches])
            result['checks'] = checks
            if not all(e<=.003 for e in err) or matches!=len(x):
                raise ValueError('quality gate')
        ratios = []
        for x in xs:
            ops = [(baseline,w),(fn,state)]
            pairs = []
            for i in range(-8,80 if final else 40):
                if clock()-start>45:
                    raise TimeoutError('trial budget')
                order = (i%2,1-i%2)
                pair = [0,0]
                for j in order:
                    f,s = ops[j]
                    _,pair[j] = timed(f,x,s)
                if i>=0:
                    pairs.append(pair)
            a,b = map(stats,zip(*pairs))
            result['rows'].append([len(x),a,b])
            ratios.append(a[0]/b[0])
            Path(name+'-'+str(final)+'-'+str(len(x))+'.json').write_text(json.dumps(pairs))
        result['ratio'] = math.prod(ratios)**(1/len(ratios))
        result['passed'] = result['ratio']>=1.05 and all(b[1]<=1.1*a[1] for _,a,b in result['rows'])
    except Exception:
        result.update(passed=False,error=traceback.format_exc()[-380:])
    sync()
    result['seconds'] = round(clock()-start,6)
    if result['seconds']>45:
        result.update(passed=False,error='over budget')
    return result


if __name__ == '__main__':
    for n in (16,128,8,64,256):
        x = torch.zeros(n,512,dtype=torch.float16).to('npu:0')
        timed(baseline,x,w)
    print('READY',torch.npu.get_device_name(0), flush=True)
    deadline = clock()+1800
    while clock()<deadline:
        if not Path('request').exists():
            time.sleep(.15)
            continue
        label = Path('request').read_text().strip()
        Path('request').unlink()
        if label=='stop':
            break
        for key in label.split():
            tag = key.rstrip('!')
            r = trial(tag,key.endswith('!'))
            Path(key+'.tmp').write_text(json.dumps(r))
            Path(key+'.tmp').rename(key+'.result')
