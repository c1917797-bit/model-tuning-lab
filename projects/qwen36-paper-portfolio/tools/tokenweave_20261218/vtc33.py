"""Isolated ALT + VTC producer/consumer test for mixed GDN, no model hook.

C=/.../candidate python -B vtc33.py --rank 0 [--device 0] [--check-ba]
Uses xy_frame30, xy_check30 and the frozen TP4 capture on one admitted NPU.
--check-ba also needs norm24, its pinned model and the observed Q38_BA_FMT.

A assembles QKVZ with cross26. B cats each field once from the same 36
runs. Both pass a *complete* QKV tensor to the opaque core boundary, make
the two original independent index_select copies for writable convolution
inputs, and deliver flat Z to gated norm. No change to BA order or MTP.
Only the data movement is timed. The real compiled FX split, GDN state,
convolution, metadata indices and model service are not in the capture.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import torch

import xy_frame30 as frame
import xy_check30 as protocol

Q, Z, HEAD = 2560, 1536, 128
STEPS = (17,48)
BF = torch.bfloat16


def need(ok, reason):
    if not ok:
        raise RuntimeError("vtc33 "+reason)


def geometry(q, pre):
    """Infer a two-run MTP1 diagnostic only. This is not a live VTC proof."""
    need(all(type(v) is int and v>0 for v in q) and
         all(type(i) is int and 0<=i<len(q) for i in pre) and
         0<len(pre)==len(set(pre))<len(q),"request geometry")
    pre = set(pre)
    spec, other = [], []
    cursor = 0
    for i, count in enumerate(q):
        need(i in pre or count==2, "ambiguous decode width")
        (other if i in pre else spec).extend(range(cursor,cursor+count))
        cursor += count
    for part in (spec,other):
        need(part==list(range(part[0],part[0]+len(part))),"interleaved requests")
    return spec,other


def check_inputs(parts,spans,ids):
    n = sum(len(x) for x in parts)
    need(len(parts)==3 and len(spans)==36 and len(ids)==2,"coverage")
    need(all(x.ndim==2 and x.shape[1]==Q+Z and x.dtype==BF and x.is_contiguous()
             and x.device==parts[0].device and not x.requires_grad for x in parts),"QKVZ geometry")
    pos = [0,0,0]
    for i,start,count in spans:
        need(type(i) is int and 0<=i<3 and start==pos[i] and count>0, "span coverage")
        pos[i]+=count
    need(pos==list(map(len,parts)),"span extent")
    groups = []
    for idx in ids:
        need(idx.ndim==1 and idx.numel()>0 and idx.device==parts[0].device
             and idx.is_contiguous() and idx.dtype in (torch.int32,torch.int64), "index")
        rows = idx.cpu().tolist()
        need(rows==list(range(rows[0],rows[0]+len(rows))),"metadata run")
        groups.extend(rows)
    need(sorted(groups)==list(range(n)),"metadata coverage")


def fields(parts,spans,direct):
    runs = [parts[i].narrow(0,start,count) for i,start,count in spans]
    if direct:
        # The private FX producer plus its unique last-axis split would
        # lower to these two real tensors. No marker enters an opaque op.
        return (torch.cat([x[:,:Q] for x in runs],dim=0),
                torch.cat([x[:,Q:] for x in runs],dim=0))
    return torch.cat(runs,dim=0).split([Q,Z],dim=-1)


def consumers(qkv,z,ids):
    # Preserve the non-interleaved branch. Both destination tensors must
    # remain privately writable, including when a group starts at row 0.
    z3 = z.reshape(len(z),-1,HEAD)
    spec = qkv.index_select(0,ids[0])
    other = qkv.index_select(0,ids[1])
    return spec,other,z3.reshape(-1,HEAD)


def storage(x):
    st = x.untyped_storage()
    begin = st.data_ptr()
    end = begin+st.nbytes()
    need(0<begin<end,"empty storage")
    return begin,end


def isolated(left,right):
    a,b = storage(left)
    c,d = storage(right)
    return b<=c or d<=a


def distinct(xs):
    return all(isolated(a,b) for i,a in enumerate(xs) for b in xs[:i])


def compare(actual,expected):
    need(len(actual)==len(expected),"result count")
    changes = []
    for x,y in zip(actual,expected):
        need(x.dtype==y.dtype==BF and x.shape==y.shape and x.device==y.device,"result ABI")
        changes.append((x.contiguous().view(torch.int16)!=y.contiguous().view(torch.int16))
                       .sum(dtype=torch.int32))
    return torch.stack(changes).cpu().tolist()


def probe(parts,spans,ids,reference,direct):
    """Independently verify logical rows, flattening, aliasing and writes."""
    qkv,z = fields(parts,spans,direct)
    n = len(reference)
    need(reference.shape==(n,Q+Z) and reference.is_contiguous() and
         qkv.stride()==(Q if direct else Q+Z,1) and z.stride()==(Z if direct else Q+Z,1)
         and qkv.storage_offset()==0 and z.storage_offset()==(0 if direct else Q),
         "source field layout")
    need(all(isolated(x,y) for x in (qkv,z) for y in (*parts,reference)) and
         isolated(qkv,z)==direct, "field alias")
    spec,other,flat = consumers(qkv,z,ids)
    need(flat.shape==(n*Z//HEAD,HEAD) and flat.stride()==(HEAD,1) and
         flat.storage_offset()==0 and (flat.data_ptr()==z.data_ptr())==direct
         and (direct or isolated(flat,z)),"unexpected Z reshape allocation")
    need(all(x.is_contiguous() and x.storage_offset()==0 and x.stride()==(Q,1)
             for x in (spec,other)) and isolated(spec,other) and
         all(isolated(x,y) for x in (spec,other) for y in (qkv,z,flat,reference,*parts,*ids)),
         "writable convolution alias")
    expected = (*[reference[:,:Q].index_select(0,i) for i in ids],
                reference[:,Q:].reshape(-1,HEAD))
    changes = compare((qkv,z,spec,other,flat),(reference[:,:Q],reference[:,Q:],*expected))
    # Exercise writable ownership without invoking any stateful convolution.
    spec.fill_(37.25)
    writes = compare((other,qkv,z,flat),(expected[1],reference[:,:Q],reference[:,Q:],expected[2]))
    other.fill_(-91.5)
    writes+=compare((spec,qkv,z,flat),(torch.full_like(spec,37.25),reference[:,:Q],
                                      reference[:,Q:],expected[2]))
    return dict(exact=not any(changes+writes),different_qkv_z_spec_other_flat=changes,
                after_writes=writes,qkv_stride=list(qkv.stride()),z_stride=list(z.stride()),
                z3_stride=list(z.reshape(n,-1,HEAD).stride()),flat_stride=list(flat.stride()),
                flat_aliases_z=flat.data_ptr()==z.data_ptr(),private_convolution_inputs=True)


def measure(parts,spans,ids,reference):
    expected = (*[reference[:,:Q].index_select(0,i) for i in ids],
                reference[:,Q:].reshape(-1,HEAD))
    start,stop = [torch.npu.Event(enable_timing=True) for _ in range(2)]
    start.record()
    stop.record()
    torch.npu.synchronize()
    def sample(direct):
        torch.npu.synchronize()
        base = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        tick = time.perf_counter_ns()
        start.record()
        for j in range(protocol.BURST):
            qkv,z = fields(parts,spans,direct)
            out = consumers(qkv,z,ids)
            del qkv,z
            if j+1<protocol.BURST:
                del out
        stop.record()
        torch.npu.synchronize()
        elapsed = (time.perf_counter_ns()-tick)/1e6
        peak = int(torch.npu.max_memory_allocated()-base)
        need(peak>=0,"peak")
        return dict(wall_ms=elapsed/protocol.BURST,device_ms=start.elapsed_time(stop)/protocol.BURST,
                    peak=peak,different=compare(out,expected))
    records = []
    for i in range(-protocol.WARM,protocol.PAIRS):
        row = dict(order="BA" if i%2 else "AB")
        records.append(row)
        for tag in row["order"]:
            row[tag] = sample(tag=="B")
            if any(row[tag]["different"]):
                return dict(exact=False,eligible=False,pairs=records,rejected=tag)
    return dict(exact=True,pairs=records,**protocol.summarize(records[protocol.WARM:],0))


def read(root,rank,f,device,npu):
    step,n,layer = f["step"],f["rows"],f["layer"]
    need((step,layer,n) in frame.FRAMES and step in STEPS and f["native_agrees"],"source frame")
    folder = root/frame.tw_inputs.PLUGIN/f"rank-{rank}"
    frame.tw_inputs.private(folder)
    path = folder/f"{step}.json"
    need(not path.is_symlink(),"manifest symlink")
    raw = path.read_bytes()
    need(sha256(raw).hexdigest()==f["metadata"][rank],"metadata drift")
    m = json.loads(raw)
    need((m["rank"],m["physical"],m["step"],m["layer"],sum(m["q"]))
         ==(rank,rank+2,step,layer,n),"identity")
    indices = geometry(m["q"],m["pre"])
    ids = tuple(torch.tensor(x,device=device,dtype=torch.long) for x in indices)
    info = m["tensors"]
    shapes = frame.tw_inputs.shapes(n,layer)
    def load(key):
        need(info[key]["fmt"]==2,"ND only "+key)
        return frame._read(folder,step,key,info[key],shapes[key]).to(device)
    norm,w,reference = (load(k) for k in ("norm2","wq","q"))
    need(reference.shape==(n,Q+Z) and w.shape==(Q+Z,5120) and
         all(npu.get_npu_format(x)==2 for x in (norm,w,reference)),"GDN TP4")
    xs,order,spans = frame._pack(norm)
    need(len(order)==n and len(spans)==36,"mapping")
    parts = tuple(torch.nn.functional.linear(x,w) for x in xs)
    check_inputs(parts,spans,ids)
    return norm,parts,spans,ids,reference


def one(root,rank,f,device,npu,check_ba):
    norm,parts,spans,ids,reference = read(root,rank,f,device,npu)
    step,layer,n = f["step"],f["layer"],f["rows"]
    result = dict(step=step,layer=layer+1,rows=n,spec_rows=len(ids[0]),non_spec_rows=len(ids[1]),
                  spec_first=int(ids[0][0].cpu())==0,cuts=list(map(len,parts)),spans=len(spans),
                  indices="inferred MTP1 from pre/q, not intercepted builder indices",
                  input_sha256=f["metadata"][rank],timing=None,exact=False,
                  ba="original norm2, no BA reorder",logical_flat_z_copy_bytes=2*n*Z)
    sources = (norm,reference,*parts,*ids)
    pins = list(map(protocol.digest,sources))
    need(bool(torch.isfinite(reference).all()),"nonfinite recorded QKVZ")
    if check_ba:
        import norm24
        weight = norm24.device_weight(torch,rank,layer+1,device)
        before = torch.nn.functional.linear(norm,weight)
        result["ba"] = dict(sha256=protocol.digest(before),fmt=norm24.fmt(),
                            original_norm2=True,reference="pinned reconstruction")
    for tag in "AB":
        result[tag] = probe(parts,spans,ids,reference,tag=="B")
        need(pins==list(map(protocol.digest,sources)),"input change")
        if not result[tag]["exact"]:
            return result
    if check_ba:
        after = torch.nn.functional.linear(norm,weight)
        result["ba"]["different"] = compare((before,),(after,))[0]
        if result["ba"]["different"] or not bool(torch.isfinite(before).all()):
            return result
        del before,after,weight
    timing = result["timing"] = measure(parts,spans,ids,reference)
    need(pins==list(map(protocol.digest,sources)),"timed input change")
    result["exact"] = timing["exact"]
    return result


@torch.no_grad()
def screen(rank,logical,check_ba):
    import torch_npu
    need(rank in range(4) and logical in range(4) and not torch.distributed.is_initialized(),
         "rank or distributed scope")
    torch.npu.set_device(logical)
    physical = frame.tw_capture.physical(logical)
    need(physical==rank+2 and logical==0 and torch.npu.device_count()==1 and torch.npu.current_device()==logical,"device")
    torch.set_num_threads(1)
    root = Path(os.environ["C"])
    plan = frame.tw_inputs.plan(root,hash_rank=rank)
    need(plan["plan_sha"]==frame.CAPTURE and
         tuple((x["step"],x["layer"],x["rows"]) for x in plan["frames"])==frame.FRAMES,
         "unexpected capture")
    device = torch.device("npu",logical)
    rows = [one(root,rank,f,device,torch_npu,check_ba) for f in plan["frames"] if f["step"] in STEPS]
    need([r["step"] for r in rows]==list(STEPS) and frame.tw_capture.physical(logical)==physical
         and not torch.distributed.is_initialized(),"incomplete")
    exact = all(r["exact"] for r in rows)
    return dict(rank=rank,logical=logical,physical=physical,capture=frame.CAPTURE,
                torch=torch.__version__,torch_npu=torch_npu.__version__,
                scripts={Path(x).name:sha256(Path(x).read_bytes()).hexdigest()
                         for x in (__file__,frame.__file__,protocol.__file__)},
                frames=rows,exact=exact,eligible_for_followup=exact and all(
                    r["timing"]["eligible"] for r in rows),
                warm=protocol.WARM,pairs=protocol.PAIRS,burst=protocol.BURST,
                floor_ms=protocol.FLOOR_MS,scope="36-run assembly + two writable splits + Z flatten",
                real_fx_proved=False,gdn_executed=False,model=False,formal=False)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rank",type=int,choices=range(4),default=0)
    cli.add_argument("--device",type=int,default=0)
    cli.add_argument("--check-ba",action="store_true")
    args = cli.parse_args()
    report = screen(args.rank,args.device,args.check_ba)
    print(json.dumps(report,sort_keys=True,allow_nan=False))
    raise SystemExit(0 if report["exact"] else 2)
