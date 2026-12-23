"""S110. Single-call query partitioning on an actual mixed paged FIA.

The embedded observer invokes the installed score only. No KV write, model
output substitution, split softmax, service timing or claims of core balance.
FlashInfer-inspired work partitioning, not a port of its GPU scheduler.
"""
from math import isfinite
from statistics import median


LIVE = rb'''
def _partition110(ql, kl):
    # TND q lengths are cumulative. Paged kv lengths are per request.
    if not (ql and len(ql)==len(kl) and len(ql)<=32 and
            all(type(n) is int and n>0 for n in ql+kl) and
            ql[-1]<=8064 and max(kl)<=66048):
        return None
    sizes=[end-begin for begin,end in zip([0]+ql,ql)]
    if not (min(sizes)>0 and min(sizes)<=2 and max(sizes)>896 and
            all(n>=m for n,m in zip(kl,sizes))):
        return None
    src=[]
    ends=[]
    limits=[]
    for i,(m,n) in enumerate(zip(sizes,kl)):
        for end in [*range(896,m,896),m]:
            src.append(i)
            ends.append(ql[i]-m+end)
            limits.append(n-m+end)
    return dict(source=src,actual_seq_lengths=ends,actual_seq_lengths_kv=limits)


def _shard110(t,body):
    import operator
    p=_partition110([operator.index(n) for n in body["actual_seq_lengths"]],
                    [operator.index(n) for n in body["actual_seq_lengths_kv"]])
    table=body["block_table"]
    # Rebuild the table on device including repeated rows. No changes to
    # query, mask, physical KV, global query order or the decode rows.
    new=t.cat([table[i:i+1] for i in p["source"]],dim=0)
    return dict(body,block_table=new,actual_seq_lengths=p["actual_seq_lengths"],
                actual_seq_lengths_kv=p["actual_seq_lengths_kv"])


def _measure110(t,op,body,live):
    import hashlib,time,operator
    def need(ok,why):
        if not ok:
            raise ValueError("S110 "+why)
    def digest(x):
        return hashlib.sha256(x.detach().cpu().contiguous().view(t.uint8).numpy()).hexdigest()
    def skip(why):
        return dict(status="skip",reason=why)
    keys=("query","key","value","atten_mask","block_table")
    fixed=dict(input_layout="TND",num_heads=6,num_key_value_heads=1,scale=0.0625,sparse_mode=3)
    if set(body)!=set(keys)|set(fixed)|{"actual_seq_lengths","actual_seq_lengths_kv","block_size"}:
        return skip("kwargs")
    if any(body[k]!=v for k,v in fixed.items()) or body["block_size"] not in (128,896):
        return skip("score ABI")
    if not all(isinstance(body[k],(list,tuple)) for k in ("actual_seq_lengths","actual_seq_lengths_kv")):
        return skip("nonhost metadata")
    try:
        ql=[operator.index(n) for n in body["actual_seq_lengths"]]
        kl=[operator.index(n) for n in body["actual_seq_lengths_kv"]]
    except TypeError:
        return skip("nonintegral length")
    p=_partition110(ql,kl)
    if p is None:
        return skip("no eligible mixed long span")
    q,k,v,mask,table=(body[name] for name in keys)
    page=body["block_size"]
    if not (all(t.is_tensor(x) and x.device==q.device for x in (q,k,v,mask,table,live)) and
            q.device.type=="npu" and not t.npu.is_current_stream_capturing() and
            tuple(q.shape)==tuple(live.shape)==(ql[-1],6,256) and
            q.dtype==live.dtype==k.dtype==v.dtype==t.bfloat16 and k.shape==v.shape and
            tuple(k.shape[1:]) in ((page,256),(1,page,256),(page,1,256)) and
            mask.dtype in (t.bool,t.uint8,t.int8) and tuple(mask.shape)==(2048,2048) and
            table.ndim==2 and table.dtype in (t.int32,t.int64) and
            len(table)>=len(ql) and table.shape[1]*page>=max(kl)):
        return skip("unsupported tensor ABI")
    stream=t.npu.current_stream()
    ref=live.detach().cpu().contiguous()
    need(bool(t.isfinite(ref).all()),"nonfinite reference")
    def stamp():
        return [(x.data_ptr(),x.storage_offset(),tuple(x.shape),tuple(x.stride())) for x in
                (q,k,v,mask,table,live)]
    old=stamp()
    before=table.detach().cpu().contiguous()
    unique=set()
    for i,n in enumerate(kl):
        ids=before[i,:(n+page-1)//page].tolist()
        need(min(ids)>=0 and max(ids)<len(k),"KV block range")
        unique.update(ids)
    def pages(x):
        # Bound host/device temporary memory. Hash all active blocks, including
        # physical tail capacity. Do not copy the full KV pool or store RAW.
        h=hashlib.sha256()
        flat=x.detach().view(len(x),page,256)
        index=sorted(unique)
        for start in range(0,len(index),128):
            ids=t.tensor(index[start:start+128],device=x.device,dtype=t.long)
            h.update(flat.index_select(0,ids).cpu().contiguous().view(t.uint8).numpy())
        return h.hexdigest()
    def inputs():
        return dict(query=digest(q),key=pages(k),value=pages(v),atten_mask=digest(mask),
                    block_table=digest(table),score=digest(live))
    pins=inputs()
    arg=_shard110(t,body)
    need(all(arg[s] is body[s] for s in ("query","key","value","atten_mask")) and
         t.equal(arg["block_table"].cpu(),before[p["source"]]),"table or tensor binding")
    del arg
    sizes=[end-beg for beg,end in zip([0]+ql,ql)]
    record=dict(status="measured",args=dict(fixed,actual_seq_lengths=ql,
                actual_seq_lengths_kv=kl,block_size=page),split=p,hashes=pins,
                shapes={s:dict(shape=list(body[s].shape),stride=list(body[s].stride()),
                               dtype=str(body[s].dtype)) for s in keys},
                active_blocks=len(unique),probe=[],pairs=[])
    ptrs={x.untyped_storage().data_ptr() for x in (q,k,v,mask,table,live)}
    def compare(y):
        need(y.device==q.device and y.dtype==ref.dtype and y.shape==ref.shape and
             y.untyped_storage().data_ptr() not in ptrs,"score geometry or alias")
        host=y.detach().cpu().contiguous()
        diff=(host.view(t.int16)!=ref.view(t.int16)).reshape(len(host),-1).sum(dim=1)
        return [int(part.sum()) for part in diff.split(sizes)]
    def call(arm):
        return op(**(body if arm=="A" else _shard110(t,body)))[0]
    def trial(arm):
        stream.synchronize()
        base=t.npu.memory_allocated()
        tic=time.perf_counter_ns()
        start.record()
        outputs=[call(arm) for _ in range(4)]
        stop.record()
        stream.synchronize()
        wall=(time.perf_counter_ns()-tic)/4000000
        device=start.elapsed_time(stop)/4
        held=int(t.npu.memory_allocated()-base)
        need(len({x.untyped_storage().data_ptr() for x in outputs})==4,"reused output")
        return dict(wall_ms=wall,device_ms=device,held_bytes=held,counts=[compare(y) for y in outputs])
    # A and B have identical query, physical KV and mask. Every reference
    # check occurs outside both clocks. Never use a candidate as model input.
    for arm in "ABBA":
        counts=compare(call(arm))
        record["probe"].append(dict(arm=arm,counts=counts))
        if any(counts):
            break
    else:
        start=t.npu.Event(enable_timing=True)
        stop=t.npu.Event(enable_timing=True)
        start.record()
        stop.record()
        for i in range(14):
            row=dict(order=("AB","BA")[i%2])
            record["pairs"].append(row)
            for arm in row["order"]:
                row[arm]=trial(arm)
                if any(any(c) for c in row[arm]["counts"]):
                    break
            else:
                continue
            break
    need(t.npu.current_stream()==stream and old==stamp() and pins==inputs(),"input drift")
    record["unchanged"]=True
    return record
'''
exec(LIVE)


def _need(ok, why):
    if not ok:
        raise ValueError("S110 " + why)


def _trace(ql, kl, source):
    """Enumerate (original request, visible KV endpoint) per absolute Q row."""
    rows = []
    _need(len(ql) == len(kl) == len(source), "length count")
    for i, (start, end, n) in enumerate(zip([0]+ql, ql, kl)):
        _need(0 < end-start <= n and end <= 8064, "sequence length")
        rows.extend((source[i], n-end+j+1) for j in range(start, end))
    return rows


def _validate(record):
    import re
    a = record["args"]
    q, kv, page = a["actual_seq_lengths"], a["actual_seq_lengths_kv"], a["block_size"]
    _need(a == dict(input_layout="TND", num_heads=6, num_key_value_heads=1, scale=0.0625,
                    sparse_mode=3, actual_seq_lengths=q, actual_seq_lengths_kv=kv,
                    block_size=page) and page in (128, 896), "FIA ABI")
    split = record["split"]
    _need(split and split == _partition110(q, kv), "split binding")
    orig = _trace(q, kv, list(range(len(q))))
    new = _trace(split["actual_seq_lengths"], split["actual_seq_lengths_kv"], split["source"])
    _need(orig == new, "changed causal rows")
    shapes = record["shapes"]
    names = {"query","key","value","atten_mask","block_table"}
    _need(set(shapes) == names and set(record["hashes"]) == names|{"score"}
          and all(re.fullmatch(r"[a-f0-9]{64}", s) for s in record["hashes"].values())
          and record["unchanged"] is True, "operand proof")
    _need(all(len(item["shape"]) == len(item["stride"]) and
              all(type(x) is int and x > 0 for x in item["shape"]+item["stride"])
              for item in shapes.values()), "operand extent")
    key = shapes["key"]["shape"]
    rows, cols = shapes["block_table"]["shape"]
    _need(shapes["query"]["shape"] == [q[-1], 6, 256] and
          shapes["value"]["shape"] == key and
          key[1:] in ([page,256], [1,page,256], [page,1,256]) and
          all(shapes[k]["dtype"] == "torch.bfloat16" for k in ("query", "key", "value"))
          and shapes["atten_mask"]["shape"] == [2048,2048]
          and shapes["atten_mask"]["dtype"] in ("torch.bool","torch.int8","torch.uint8")
          and rows >= len(q) and cols*page >= max(kv)
          and shapes["block_table"]["dtype"] in ("torch.int32","torch.int64")
          and type(record["active_blocks"]) is int and
          0 < record["active_blocks"] <= min(key[0], sum((k+page-1)//page for k in kv)), "geometry")
    return [b-a for a,b in zip([0]+q, q)]


def _clock(rows, key):
    a, b = ([r[arm][key] for r in rows] for arm in "AB")
    savings = [x-y for x, y in zip(a, b)]
    orders = {o:median(savings[i::2]) for i,o in enumerate(("AB", "BA"))}
    wins = sum(d > 0 for d in savings)
    return dict(a_ms=median(a), b_ms=median(b), saved_ms=median(savings), wins=wins,
                by_order=orders, passed=wins >= 10 and median(savings) >= 0.261 and
                min(orders.values()) > 0)


def audit(record):
    """Only a score screen, with explicit missing/negative evidence."""
    if record["status"] == "skip":
        _need(set(record) == {"status","reason"} and record["reason"], "skip reason")
        return dict(status="skip", reason=record["reason"], exact=False, advance=False)
    _need(record["status"] == "measured", "status")
    sizes = _validate(record)

    def diff(counts):
        _need(len(counts) == len(sizes) and
              all(type(n) is int and 0 <= n <= width*1536 for n,width in zip(counts, sizes)),
              "mismatch coverage")
        return sum(counts)

    proof, pairs = record["probe"], record["pairs"]
    _need(0 < len(proof) <= 4, "empty probe")
    for i, row in enumerate(proof):
        _need(row["arm"] == "ABBA"[i], "probe order")
        if diff(row["counts"]):
            _need(i == len(proof)-1 and not pairs, "timed after numerical failure")
            return dict(status="probe_drift", exact=False, advance=False, arm=row["arm"],
                        probe=i, counts=row["counts"], widths=sizes)
    _need(len(proof) == 4 and 0 < len(pairs) <= 14, "partial probe or timing")
    for i, row in enumerate(pairs):
        order = ("AB","BA")[i%2]
        _need(row["order"] == order, "order")
        for j, arm in enumerate(order):
            trial = row[arm]
            _need(all(type(trial[key]) in (int,float) and isfinite(trial[key]) and trial[key] > 0
                      for key in ("wall_ms","device_ms")) and type(trial["held_bytes"]) is int
                  and len(trial["counts"]) == 4, "clock, bytes or calls")
            if sum(diff(c) for c in trial["counts"]):
                _need(i == len(pairs)-1 and set(row) == {"order",*order[:j+1]}, "ignored failure")
                return dict(status="timing_drift", exact=False, advance=False,
                            arm=arm, pair=i, counts=trial["counts"], widths=sizes)
    _need(len(pairs) == 14, "missing timing")
    wall = _clock(pairs[2:], "wall_ms")
    device = _clock(pairs[2:], "device_ms")
    return dict(status="measured", exact=True, advance=wall["passed"] and device["passed"],
                wall=wall, device=device, formal=False, scope="one mixed FIA",
                per_call_ms_for_one_pct=dict(q32=1.020, q64=0.850))
