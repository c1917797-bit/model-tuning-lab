"""Frozen TP4 A/B for one tri21 internal edge. See alt22.md."""
from hashlib import sha256
from pathlib import Path


PROTOCOL = "2937a8fb53f013f1c570270a72d2c43d4a92065ac925cf39e3f3218a5e88c031"
TRI = "5a09b4ec6b2abe04f1addeb5686308a9ad4c10c3f3391a5baafa4fb2a044901d"


def width(n):
    unit = 384 if n>=1152 else 12
    return (n+3*unit//2)//(3*unit)*unit


def geometry(n):
    k = width(n)
    return [k,k,n-2*k]


def summarize_core(geom,workers):
    # Reuse the same order, all-rank coverage, timing and per-arm peak
    # audit. Only the k policy differs from the original two-piece protocol.
    path = HERE/"alt_edge.py"
    check(sha(path)==EDGE,"arm summary drift")
    source = path.read_text(encoding="utf-8")
    first = source.index("def summarize(geometry,workers):")
    source = source[first:source.index("def audit(root,out):",first)]
    anchor = "((n+23)//24)*12"
    check(source.count(anchor)==1,"cut audit")
    scope = dict(vars(alt_edge),ARMS=ARMS,sequence=sequence,width=width)
    exec(compile(source.replace(anchor,"width(n)"),"<alt22.audit>","exec"),scope)
    row = scope["summarize"](geom,workers)
    row["piece_rows"] = geometry(geom[2])
    return row


PREPARE = '''    device = d["x"].device
    programs,hashes = variants()
    core = programs["three"].__globals__
    parts = programs["pieces"].__globals__
    idx,inv = order = core["indices"](t,device,n,k)
    packed = t.index_select(d["res"],0,idx)
    # Model independent predecessors. In A, the preceding layer prepared a
    # contiguous residual on main. In B, it produced three distinct tensors
    # on stream. No cross-stream source is released during construction.
    t.npu.synchronize()
    try:
        with t.npu.stream(stream):
            chunks = tuple(t.index_select(d["res"],0,sel) for sel in
                           (idx[:k],idx[k:2*k],idx[2*k:]))
    finally:
        t.npu.synchronize()
    edge = parts["ResidualPieces"](chunks,stream,order,k)
    by_arm = {arm:dict(d,res=res,packed_in=True,packed_out=True)
              for arm,res in (("three",packed),("pieces",edge))}
    result = dict(cut=k, trace={}, samples=[], compute_sha256=hashes)

'''

VERIFY = '''    def verify(out,arm):
        if arm=="three":
            check(out["res2"].is_contiguous(),"residual cat")
            logical = t.index_select(out["res2"],0,inv)
        else:
            logical = parts["logical_residual"](t,out["res2"],stream,order,k)
        return runner.failed(t,dict(out,res2=logical),d,FIELDS)

'''


def protocol(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing TP4 protocol")
    data = path.read_bytes()
    if sha256(data).hexdigest()!=PROTOCOL:
        raise ValueError("TP4 protocol drift")
    text = data.decode("utf-8")
    for first,after,replacement in (
            ('    device = d["x"].device', '    def ar(y):', PREPARE),
            ('    def verify(out):', '    def sample(arm,retain):', VERIFY),
            ('    old = alt_edge.summarize','    for w in workers:',
             '    row = summarize_core(geom,workers)\n')):
        if text.count(first)!=1 or text.count(after)!=1:
            raise ValueError("protocol boundary")
        i = text.index(first)
        text = text[:i]+replacement+text[text.index(after,i):]
    for old,new,count in (
            ("TASO-inspired single-Q projection","Separate residual buffers",1),
            ("paper21_flow","alt22_flow",3),
            ('"paper21_"+arm','"alt22_"+arm',1),
            ('"paper21_owner.sh","paper21_replay.py"',
             '"alt22_owner.sh","alt22_replay.py","paper21_replay.py"',1),
            ('ARMS = ("alt", "taso_q")','ARMS = ("three", "pieces")',1),
            ('"tw19altlive"','"tw21tl"',1),
            ('sha(manifest) == ALT','sha(manifest) == TRI',1),
            ('doc["alt_base"] == base.VARIANT_PIN',
             'doc["alt_base"] == base.VARIANT_PIN and doc["tri21_base"] == ALT\n'
             '          and doc["tri21_gdn"] is False and pins["tw_live.py"] == flow.LIVE_SHA',1),
            ('hashes["alt"]','hashes["three"]',1),
            ('alt_deployment=ALT','alt_deployment=ALT, tri_deployment=TRI',1),
            ('"packed_in_to_packed_out"','"internal_own_input_to_own_output"',1),
            ('weights="shared_next_projection", timed_fields=["norm2","q","packed_res2"]',
             'piece_rows={str(n):geometry(n) for _,_,n in runner.FRAMES}, timed_fields=list(FIELDS)',1),
            ('k = ((n+23)//24)*12','k = width(n)',1),
            ('fn(t,inputs,ar,norm','fn(t,by_arm[arm],ar,norm',1),
            ('bad = [verify(x) for x in saved]','bad = [verify(x,arm) for x in saved]',1),
            ('"taso_q_vs_alt"','"pieces_vs_three"',1)):
        if text.count(old)!=count:
            raise ValueError("protocol anchor "+old)
        text = text.replace(old,new)
    return compile(text, "<alt22 frozen replay>", "exec")


exec(protocol(Path(__file__).resolve().with_name("paper21_replay.py")),globals())
