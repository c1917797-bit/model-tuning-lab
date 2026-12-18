import json, statistics, time
import torch, torch_npu
torch.set_num_threads(1)
torch.manual_seed(1218)
torch.npu.set_device(0)
print(torch.npu.get_device_name(0), flush=True)
w = torch.randn(1024, 1024).half()
a = w.to('npu:0').t()
b = a.contiguous()
assert not a.is_contiguous() and b.is_contiguous()
def run(x, weight):
    torch.npu.synchronize()
    start = time.perf_counter_ns()
    y = torch.mm(x, weight)
    torch.npu.synchronize()
    return y, (time.perf_counter_ns()-start)/1000
for m in (16, 128, 512):
    host = torch.randn(m,1024).half()
    ref = host.float() @ w.float().t()
    x = host.to('npu:0')
    errors = []
    for weight in (a,b):
        y,_ = run(x,weight)
        assert y.device.type == 'npu'
        rel = ((y.cpu().float()-ref).norm()/ref.norm()).item()
        assert rel < 0.002, rel
        errors.append(rel)
    for _ in range(10):
        run(x,a)
        run(x,b)
    pairs=[]
    for i in range(40):
        order = (a,b) if i%2==0 else (b,a)
        times = [round(run(x,t)[1],2) for t in order]
        pairs.append(times if i%2==0 else times[::-1])
    print(json.dumps(dict(m=m,errors=errors,pairs=pairs)),flush=True)
