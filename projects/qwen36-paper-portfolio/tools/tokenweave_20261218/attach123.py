"""S123. Plug a layout-only GDN candidate into the S60 B observer."""
from hashlib import sha256
import observe97
import hhk123


def render(blob):
    if sha256(blob).hexdigest()!=observe97.PARENT or blob.count(observe97.ANCHOR)!=1:
        raise ValueError("S60 drift")
    out=blob.replace(observe97.ANCHOR,b"""            with _install123(torch,where.parent,step+1,rows,ctx):
                answer=old(self,*a,**kw)""")+b"\n"+hhk123.LIVE
    compile(out,"<S123>","exec")
    return out


def read(root):
    return hhk123.read(root)
