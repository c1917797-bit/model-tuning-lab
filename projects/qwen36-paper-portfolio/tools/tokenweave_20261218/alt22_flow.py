"""Remove only cat(res2) -> narrow(res) on internal ALT residual edges."""
from hashlib import sha256

INPUT_SHA = "390dc1d4b65905eab281e0fc56f2d5cfe7d8a586a386ec677566576137cb44b7"
LIVE_SHA = "62329ccd506f2ed124a6efa4d8fb0bfb2cb9f2a6299efeb0321f414b46ae0534"


EDGE = '''class ResidualPieces:
    """One-use ALT payload. All data reads in measure stay on its owner stream."""
    __slots__ = ("chunks","stream","order","cut")

    def __init__(self,chunks,stream,order,cut):
        if stream is None or type(chunks) is not tuple or len(chunks) != 3:
            raise ValueError("invalid residual owner")
        n = len(order[0])
        if (tuple(len(x) for x in chunks) != (cut,cut,n-2*cut) or
                not all(x.is_contiguous() for x in chunks)):
            raise ValueError("invalid residual geometry")
        self.chunks,self.stream,self.order,self.cut = chunks,stream,order,cut


def logical_residual(t,edge,stream,order,k):
    """Verification only. Fence the extra main-stream read even on failure."""
    if (type(edge) is not ResidualPieces or edge.stream is not stream or
            edge.order is not order or edge.cut != k):
        raise ValueError("wrong residual verification context")
    # compute acquired every AddNorm2 before returning. Hold edge across
    # the fence, so the allocator cannot recycle chunks before cat reads.
    try:
        packed = t.cat(edge.chunks)
    finally:
        used = t.npu.Event()
        used.record()
        with t.npu.stream(stream):
            stream.wait_event(used)
    return t.index_select(packed,0,order[1])


'''


def rewrite(source,pin,name,replacements):
    if type(source) is not bytes or sha256(source).hexdigest()!=pin:
        raise ValueError("unapproved three-piece " + name)
    text = source.decode("utf-8")
    for old,new in replacements:
        if text.count(old)!=1:
            raise ValueError("ambiguous residual anchor "+old)
        text = text.replace(old,new)
    result = text.encode("utf-8")
    compile(result,"<alt22."+name+">","exec")
    return result


def render(source: bytes) -> bytes:
    return rewrite(source,INPUT_SHA,"tw_lean.py",(
        ("def compute(t, d, ar, norm,",EDGE+"def compute(t, d, ar, norm,"),
        ('''    if packed_in and not d["res"].is_contiguous():
        raise ValueError("packed residual must be contiguous")
''','''    if (packed_in or packed_out) and stream is None:
        raise ValueError("residual edges require one communication stream")
    if packed_in:
        edge = d["res"]
        if (type(edge) is not ResidualPieces or edge.stream is not stream or
                edge.order is not order or edge.cut != k):
            raise ValueError("wrong ALT residual consumer")
'''),
        ('or len(d["res"]) != n or','or (not packed_in and len(d["res"]) != n) or'),
        ('r = d["res"].narrow(0, i*k, len(select))','r = edge.chunks[i]'),
        ('''            if RESTORE == "select":
                packed = t.cat([piece[name] for piece in pending])
''','''            if packed_out and key == "res2":
                # All three buffers were allocated by AddNorm2 on stream.
                # The next AddNorm1 reads those exact buffers on that same
                # stream. No main read, transfer, copy or record_stream.
                out[key] = ResidualPieces(tuple(piece[name] for piece in pending),
                                          stream,order,k)
                continue
            if RESTORE == "select":
                packed = t.cat([piece[name] for piece in pending])
'''),
        ('''                if packed_out and key == "res2":
                    out[key] = packed
                else:
                    out[key] = t.index_select(packed, 0, inv)''',
         '                out[key] = t.index_select(packed, 0, inv)')))


def render_live(source: bytes) -> bytes:
    # The opaque ALT marker, next-layer identity, 62-link check, verification
    # count, native oracle and host queue are identical to the measured tri21.
    return rewrite(source,LIVE_SHA,"tw_live.py",(
        ('self.compare(t.index_select(out["res2"],0,self.order[1]),ref_res)',
         'self.compare(flow.logical_residual(t,out["res2"],self.stream,self.order,self.k),ref_res)'),))
