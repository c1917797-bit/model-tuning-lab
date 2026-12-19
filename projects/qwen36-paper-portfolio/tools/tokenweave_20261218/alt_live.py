"""Adapt only the pinned depth-two live block. The paired flow implements layout."""
from hashlib import sha256

INPUT_SHA256 = "4d1633f04ff3acb3a90685ab75d6d0a767c4d87b5c51134dfa9fd0468332a1be"

MARKER = '''class _AltResidual:
    # Only the owning Block knows the tensor. No tensor methods or payload.
    __slots__=()

    def __bool__(self):
        raise RuntimeError("ALT residual used as a value")


def _deny_alt(args,kw):
    for value in args:
        if type(value) is _AltResidual:
            raise RuntimeError("ALT residual bypass")
    for value in kw.values():
        if type(value) is _AltResidual:
            raise RuntimeError("ALT residual keyword bypass")


'''

NORM1 = '''            residual=args[1]
            if self.layer==0:
                check(self.pending_alt is None and self.alt_links==0 and
                      type(residual) is not _AltResidual,"ALT unexpected initial edge")
                native_res=residual
            else:
                edge=self.pending_alt
                check(edge is not None and edge[0]==self.layer and residual is edge[1]
                      and self.alt_links+1==self.layer,"ALT residual consumer")
                residual,native_res=edge[2],edge[3]
                self.pending_alt=None
                self.alt_links+=1
            self.d.update(res=residual,w1=args[2],packed_in=self.layer!=0,packed_out=self.layer!=62)
            self.phase="up"
            self.token,self.res_token=object(),object()
            if self.verify:
                check(native_res is not None,"ALT missing native residual")
                self.native,_,self.res_native=op(self.native,native_res,*args[2:],**kw)
'''

OUTPUT = '''        check(self.pending_alt is None and self.alt_links==self.layer,"ALT edge count")
        if self.verify:
            if self.layer<62:
                self.compare(t.index_select(out["res2"],0,self.order[1]),ref_res)
            else:
                self.compare(out["res2"],ref_res)
            self.compare(out["norm2"],self.native)
        if self.layer<62:
            marker=_AltResidual()
            self.pending_alt=(self.layer+1,marker,out["res2"],ref_res if self.verify else None)
            residual=marker
        else:
            residual=out["res2"]
'''


def render(source:bytes)->bytes:
    if type(source) is not bytes or sha256(source).hexdigest()!=INPUT_SHA256:
        raise ValueError("unexpected depth-two tw_live.py")
    body = source.decode("utf-8")

    def change(old,new):
        nonlocal body
        if body.count(old)!=1:
            raise ValueError("ambiguous ALT anchor "+old)
        body = body.replace(old,new)

    change("class Block:",MARKER+"class Block:")
    change("        self.done=[]","        self.done=[]\n        self.pending_alt=None\n        self.alt_links=0")
    for name in ("gemm","reduce","swiglu"):
        line = f"    def {name}(self,op,*args,**kw):\n"
        change(line,line+"        _deny_alt(args,kw)\n")
    line = "    def norm(self,op,*args,**kw):\n"
    change(line,line+'''        if self.phase=="norm1":
            _deny_alt(args[:1]+args[2:],kw)
        else:
            _deny_alt(args,kw)
''')
    change('''            self.d.update(res=args[1],w1=args[2])
            self.phase="up"
            self.token,self.res_token=object(),object()
            if self.verify:
                self.native,_,self.res_native=op(self.native,*args[1:],**kw)
''',NORM1)
    change('''        if self.verify:
            self.compare(out["res2"],ref_res)
            self.compare(out["norm2"],self.native)
''',OUTPUT)
    change('return out["norm2"],None,out["res2"]','return out["norm2"],None,residual')
    change('            check(self.phase is None and self.done==list(range(63)),"FX coverage")',
           '''            check(self.phase is None and self.done==list(range(63)),"FX coverage")
            check(self.pending_alt is None and self.alt_links==62 and
                  len(self.flags)==(189 if self.verify else 0),"ALT coverage")''')
    compile(body,"<tw_live.alt>","exec")
    return body.encode("utf-8")
