"""S126. Measure two non-overlapping mixed windows on one forward.

Alternate THK and HHK by layer window and step. Use the original S109
diagnostic after the target returns, never change the actual FIA answer.
"""
from hashlib import sha256
import inspect
from types import FunctionType

import chain109
import cycle32
import hhk123
import observe97
import shadow126
import tap69


def once(blob,left,right):
    if blob.count(left)!=1:
        raise ValueError("S126 anchor "+repr(left))
    return blob.replace(left,right)


WINDOW=rb'''
_STEPS126=tuple(range(532,579,3))
_pending126=[]
_control126=[]


def _order126(step):
    return "AH" if _STEPS126.index(step)%4 in (0,3) else "HA"


def _flush126(t,root):
    while _pending126:
        line,pair=_pending126[0]
        if not all(f.events["attention7.start"].query() for f in pair):
            return
        cycles=[]
        for f in pair:
            rec=f.receipt()
            cycles.append(dict(offset=f.offset,arm=f.arm,n=rec["n"],ms=rec["ms"]))
        path=root/("cycle126-r%d.jsonl"%line["rank"])
        _need41(not path.is_symlink(),"S126 output")
        with path.open("x" if line["step"]==_STEPS126[0] else "a") as out:
            print(_json41.dumps(dict(line,cycles=cycles),separators=(",",":"),allow_nan=False),file=out)
        _pending126.pop(0)


def _joint126(t,worker,root,step,rows,ctx,call):
    if ctx.cudagraph_runtime_mode.name!="NONE" or getattr(ctx,"capturing",False):
        return call()
    if t.npu.is_current_stream_capturing():
        return call()
    _flush126(t,root)
    if _mode109(ctx,rows)=="chain":
        return _run109(t,worker,root,step,rows,"chain",call)
    with _install123(t,root,step,rows,ctx):
        geometry=[[p,w] for _,p,w in rows]
        if step not in _STEPS126 or not _eligible29(geometry):
            return call()
        from tw_capture import physical
        rank=t.distributed.get_rank()
        _need41(physical(rank)==rank+2 and rank==t.npu.current_device()
                and t.distributed.get_world_size()==4 and not _control126,"S126 environment")
        order=_order126(step)
        layers=getattr(worker.model,"language_model",worker.model).model.layers
        early,late=[_Frame29(t,step,geometry,off,arm) for off,arm in zip((0,8),order)]
        line=dict(step=step,order=order,rank=rank,pid=_os41.getpid(),physical=rank+2,
                  layout=_sha41(_json41.dumps(rows,separators=(",",":")).encode()).hexdigest())
        # Both views forward every other layer. No replay or second cache update.
        result=early.invoke(lambda:late.invoke(call,layers),layers)
        _need41(not _control126,"S126 adapter restoration")
        _pending126.append((line,(early,late)))
        return result
'''


def timed():
    prefix=b"def register():\n    pass\n"
    source=cycle32.render(prefix)[len(prefix):].split(b"def _write29(",1)[0]
    for left,right in (
        (b"def __init__(self,t,index,rows):",b"def __init__(self,t,index,rows,offset,arm):"),
        (b"self.layer = -1",b"self.offset,self.arm=offset,arm\n        self.layer = -1-offset"),
        (b"layers[i].mlp",b"layers[i+self.offset].mlp"),
        (b"self.layer==62",b"self.layer==62-self.offset"),
        (b"            out = fn(*args,**kw)", b'''            if name=="fla":
                _need41(not _control126,"S126 nested prefill adapter")
                _control126.append((self.arm,self.layer+self.offset+1))
                try:
                    out = fn(*args,**kw)
                finally:
                    _control126.pop()
            else:
                out = fn(*args,**kw)''')):
        source=once(source,left,right)
    return source


def render(blob):
    if sha256(blob).hexdigest()!=observe97.PARENT:
        raise ValueError("S60 drift")
    src=tap69.LIVE
    helper=src[:src.index(b"def _score69")]+src[src.index(b"def _private69"):src.index(b"def _bind69")]
    core=chain109.LIVE
    core=core[:core.index(b"    decode=[w for")]+core[core.index(b"\ndef _local109"):]
    # The mixed path does not invoke S110. Only the ragged chain is observed.
    core=shadow126.attach(core)
    native=once(hhk123.LIVE,b"        if reason:",b"""        if reason is None and _control126:
            arm,layer=_control126[-1]
            _need41(entry["count"]==layer+1-(layer+1)//4,"S126 active GDN index")
            if arm=="A":
                reason="control"
        if reason:""")
    out=once(blob,observe97.ANCHOR,b"""            answer=_joint126(torch,self,where.parent,step+1,rows,ctx,
                             lambda:old(self,*a,**kw))""")
    out+=b"\n"+helper+core+b"\n"+native+timed()+WINDOW
    compile(out,"<S126>","exec")
    return out


def read(root):
    # Preserve the S123 ABI checks. Explicit control calls are verified
    # per interval against the schedule in read126.py.
    ns=dict(vars(hhk123))
    src=once(inspect.getsource(hhk123._audit),'"layout","positional"', '"layout","positional","control"')
    exec(compile(src,"<S126 counts>","exec"),ns)
    tally=FunctionType(hhk123.read.__code__,ns)(root)
    clocks=[sha256((root/("cycle126-r%d.jsonl"%r)).read_bytes()).hexdigest() for r in range(4)]
    return dict(hhk123=tally,cycle126=clocks,chain126=chain109.read(root))
