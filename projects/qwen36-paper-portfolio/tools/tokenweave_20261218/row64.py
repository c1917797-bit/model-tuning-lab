"""Build the S64 Q32 row observer from the unmodified S60 probe.

render(probe) returns bytes for the new cache41_probe.py. The installed
tw_observe.py must end with those exact bytes. Only the generated functions
run in inference workers. The evidence directory stays on the owning host.

For each selected step q38_row64/rank-{0..3}.jsonl repeats the cache header
(schema 64), step, layout, mode, replay and original states. rows[i] is a
flat list of hashes for states[i], ordered by batch slot then by active
subrow. K/V and SSM have q rows per request. Conv has 2+q rows including
history. groups holds the original metadata-group lists hashed as slots
by cache41, with each layer indexed through the original metadata_groups.
These are post-forward writes, not evidence of subsequent reads.
"""
from hashlib import sha256


S60 = "8bb7bdc2ac9d59e54a1a244242956fbd2f1067acd506613f35c03e93b0e0d28d"


EXTRA = b'''
_SIZES64={"ssm":12*128*128*4,"conv":2560*2,"k":256*2,"v":256*2}
_ORDER64=tuple((i,k) for i in range(64)
               for k in (("k","v") if i%4==3 else ("ssm","conv")))


def _select64(seen32,rows):
    return seen32 and 1<len(rows)<32 and all(
        start>=32768 and q in (1,2) for _,start,q in rows)


def _digest64(cpu,name,count,index,parts):
    # This is the same contiguous uint8 CPU copy already owned by _full41.
    # No tensor slices, dtype conversions, additional device access or copies.
    _need41(cpu.device.type=="cpu","row64 host buffer")
    raw=memoryview(cpu.numpy()).cast("B")
    size=_SIZES64[name]
    _need41(len(raw)==size*count and parts[index] is None,"row64 active span")
    whole=_sha41(raw).hexdigest()
    parts[index]=[_sha41(raw[j:j+size]).hexdigest() for j in range(0,len(raw),size)]
    return whole


def _submit64(pool,buf,name,rows,index,parts):
    if parts is None:
        return pool.submit(_digest41,buf)
    n=sum(row[2] for row in rows)
    if name=="conv":
        n+=2*len(rows)
    return pool.submit(_digest64,buf,name,n,index,parts)


def _write64(stream,where,header,step,layout,mode,replay,data,rows,parts,groups):
    states=data["states"]
    _need41(_sha41(_json41.dumps(groups).encode()).hexdigest()==data["slots"] and
            groups[data["metadata_groups"][0]]==data["sequence"],"row64 slot map")
    widths=[len(ids) for ids,_ in data["sequence"]]
    _need41(widths==[q for _,_,q in rows] and
            len(states)==len(parts)==len(_ORDER64),"row64 coverage")
    for (i,k,n,_),pair,sub in zip(states,_ORDER64,parts):
        count=sum(widths)+(2*len(rows) if k=="conv" else 0)
        _need41((i,k)==pair and sub is not None and
                len(sub)==count and n==count*_SIZES64[k],"row64 channel")
    if stream is None:
        folder=where.parent/"q38_row64"
        folder.mkdir(mode=0o700,parents=False,exist_ok=True)
        _need41(not folder.is_symlink() and not folder.stat().st_mode & 0o077,
                "row64 directory")
        path=folder/("rank-%d.jsonl"%header["rank"])
        fd=_os41.open(path,_os41.O_WRONLY|_os41.O_CREAT|_os41.O_EXCL,0o600)
        stream=_os41.fdopen(fd,"w",encoding="utf-8",buffering=1)
    record=dict(header,schema=64,step=step,layout=layout,mode=mode,replay=replay,
                states=states,rows=parts,groups=groups)
    print(_json41.dumps(record,separators=(",",":"),allow_nan=False),file=stream)
    return stream


'''


def render(probe: bytes) -> bytes:
    if type(probe) is not bytes or sha256(probe).hexdigest() != S60:
        raise ValueError("expected exact S60 Q32 cache41_probe.py")
    changes = (
        (b"def _full41(t,runner,ctx,rows,pool):",
         EXTRA+b"def _full41(t,runner,ctx,rows,pool,parts64=None,groups64=None):"),
        (b"pool.submit(_digest41,buf)]",
         b"_submit64(pool,buf,name,rows,len(expected),parts64)]"),
        (b"    return dict(page=page,slots=",
         b"    if groups64 is not None:\n"
         b"        groups64.extend(mappings)\n"
         b"    return dict(page=page,slots="),
        (b"    stream=pool=None\n    step=0",
         b"    stream=pool=stream64=header64=None\n    seen32=False\n    step=0"),
        (b"        nonlocal stream,pool,step\n",
         b"        nonlocal stream,pool,step,stream64,header64,seen32\n"),
        (b"            print(_json41.dumps(dict(schema=41,source=sha(__file__),",
         b"            header64=dict(schema=41,source=sha(__file__),"),
        (b'                candidate=bool(_os41.getenv("Q38_WEAVE_DIR")))),file=stream)',
         b'                candidate=bool(_os41.getenv("Q38_WEAVE_DIR")))\n'
         b'            print(_json41.dumps(header64),file=stream)'),
        (b"        data=_full41(torch,self,ctx,rows,pool)",
         b"        seen32=seen32 or len(rows)==32\n"
         b"        parts64=[None]*128 if _select64(seen32,rows) else None\n"
         b"        groups64=[] if parts64 is not None else None\n"
         b"        data=_full41(torch,self,ctx,rows,pool,parts64,groups64)"),
        (b"        return answer\n    forward._cache41=True",
         b"        if parts64 is not None:\n"
         b"            stream64=_write64(stream64,where,header64,step,layout,mode,len(calls),\n"
         b"                              data,rows,parts64,groups64)\n"
         b"        return answer\n    forward._cache41=True"),
    )
    for old, new in changes:
        if probe.count(old) != 1:
            raise ValueError("row64 render anchor")
        probe = probe.replace(old, new)
    compile(probe, "<cache41_probe.row64>", "exec")
    return probe


def append(observer: bytes, probe: bytes) -> bytes:
    if type(observer) is not bytes or b"def _full41(" in observer:
        raise ValueError("expected original Q32 observer without cache extension")
    result = observer + b"\n" + render(probe)
    compile(result, "<tw_observe.row64>", "exec")
    return result
