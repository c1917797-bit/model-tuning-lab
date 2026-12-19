"""Stateless TP4 ALT two-piece vs three-piece. Include both residual reorders."""
from hashlib import sha256
from pathlib import Path


PROTOCOL = "2937a8fb53f013f1c570270a72d2c43d4a92065ac925cf39e3f3218a5e88c031"


def layouts(n):
    a = ((n+23)//24)*12
    b = flow.width(n)
    return {"alt":[a,n-a], "three":[b,b,n-2*b]}


PREPARE = '''    programs,hashes = variants()
    sizes = layouts(n)
    # Cache only the small integer tables, just as in the actual Block.
    # Each compute module supplies its own matching row map.
    orders = {arm: fn.__globals__["indices"](t,device,n,sizes[arm][0])
              for arm,fn in programs.items()}
    result = dict(cut=k, trace={}, samples=[], compute_sha256=hashes, piece_rows=sizes)

'''

CALL = '''    def verify(out):
        return runner.failed(t,out,d,FIELDS)

    def sample(arm,retain):
        fn = programs[arm]
        order = orders[arm]
        idx,inv = order
        first = sizes[arm][0]
        def call():
            # Charge each arm its own input pack and output inverse. There
            # is no reuse of a prepacked A tensor for candidate B.
            packed = t.index_select(d["res"],0,idx)
            args = dict(d, res=packed, packed_in=True, packed_out=True)
            out = fn(t,args,ar,norm,order,first,stream)
            del packed,args
            check(out["res2"].is_contiguous(), "residual cat")
            out["res2"] = t.index_select(out["res2"],0,inv)
            return out
'''


def protocol(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing TP4 protocol")
    data = path.read_bytes()
    if sha256(data).hexdigest() != PROTOCOL:
        raise ValueError("TP4 protocol drift")
    text = data.decode("utf-8")
    for first,after,replacement in (
            ("    idx,inv = order = base.control.indices", "    def ar(y):",PREPARE),
            ("    def verify(out):", "        dist.barrier()",CALL)):
        if text.count(first)!=1 or text.count(after)!=1:
            raise ValueError("timing boundary")
        start = text.index(first)
        text = text[:start] + replacement + text[text.index(after,start):]
    for old,new,count in (
            ("TASO-inspired single-Q projection","ALT three-piece projection",1),
            ("paper21_flow","tri21_flow",3),
            ('"paper21_"+arm','"tri21_"+arm',1),
            ('"paper21_owner.sh","paper21_replay.py"',
             '"tri21_owner.sh","tri21_replay.py","paper21_replay.py"',1),
            ('"taso_q','"three',2),
            ('"packed_in_to_packed_out"','"logical_to_logical_both_reorders_timed"',1),
            ('weights="shared_next_projection", timed_fields=["norm2","q","packed_res2"]',
             'piece_rows={str(n):layouts(n) for _,_,n in runner.FRAMES}, timed_fields=list(FIELDS)',1),
            ('    row = inspect(geom,workers)',
             '    row = inspect(geom,workers)\n'
             '    row["piece_rows"] = layouts(geom[2])\n'
             '    check(all(w["piece_rows"]==row["piece_rows"] for w in workers),"piece rows")',1)):
        if text.count(old)!=count:
            raise ValueError("protocol anchor "+old)
        text = text.replace(old,new)
    return compile(text, "<tri21 frozen replay>", "exec")


exec(protocol(Path(__file__).resolve().with_name("paper21_replay.py")),globals())
