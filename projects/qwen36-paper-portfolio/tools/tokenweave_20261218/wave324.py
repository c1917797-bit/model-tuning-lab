"""S324. Route mixed steps with no full prefill block to stock GDN and projections."""
from hashlib import sha256

BLOCK=896
LIVE="ab92eada8b28701ceec0c360d617ae418dc9132929f0d4c29213cae497e70a90"
VTC="d2ce2a3909234910a2c70d37caed13e121877308b1c5d0a9df6c74ab0ded1185"
RC4="972e4fddae97596b31680c0883bbe46bad4d4f36f617dcd7bd4c4f226059d823"


def derive(source):
    if sha256(source).hexdigest()!=RC4:
        raise ValueError("intake identity")
    return source


def change(source,a,b):
    if source.count(a)!=1:
        raise ValueError("unrecognized boundary")
    return source.replace(a,b)


def gate(raw):
    updated=dict(raw)
    live="q38_weave/tw_live.py"
    vtc="q38_weave/vtc22.py"
    if sha256(raw[live]).hexdigest()!=LIVE or sha256(raw[vtc]).hexdigest()!=VTC:
        raise ValueError("compute identity")
    updated[vtc]=change(raw[vtc],b"any(n > 2 for n in amounts.values())",
                        b"any(n >= 896 for n in amounts.values())")
    digest=sha256(updated[vtc]).hexdigest()
    rule=b"max(int(q[i+1]-q[i]) for i in range(count))"
    body=change(raw[live],rule+b"<=256:",rule+b"<896:")
    updated[live]=change(body,VTC.encode(),digest.encode())
    for name in (live,vtc):
        compile(updated[name],name,"exec")
    derive(raw["q38_weave/intake.py"])
    return updated
