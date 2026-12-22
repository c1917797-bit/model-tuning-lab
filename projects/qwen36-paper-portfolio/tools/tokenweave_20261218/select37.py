"""Selective load-time layout for the frozen projection chain.

Run as select37.py range|chain ... with the corresponding range33 or chain32
CLI. Parents are immutable. Rebuild a private namespace for each invocation.
The only changed numerical intervention is the weight format policy.
"""
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PARENTS = {"range":"585192e561c2913b44ea456b52c256f18934571ca27f823cb0fe80369c7cacad",
           "chain":"c8ba333f12383807ed4500c1d7a700e4dbc27f40f8bab023b9b61b260926d8a2",
           "pack":"d4e37573a5dc588bfaa16c9ab2d2ef29c5f6435c0793623829b3fff701387465"}


def weights(width):
    if width not in (3584,4096):
        raise ValueError("unexpected projection width")
    return ("wo","wup","wq") if width==4096 else ("wo","wup")


def edit(src, old, new):
    if src.count(old)!=1:
        raise ValueError("ambiguous anchor "+old)
    return src.replace(old,new)


def render(mode, raw):
    body = raw.replace(b"\r\n",b"\n")
    if sha256(body).hexdigest()!=PARENTS[mode]:
        raise ValueError("changed parent "+mode)
    src=body.decode()
    if mode=="range":
        src=edit(src,'stage="range33"','stage="range37"')
        src=edit(src,'("range33.py","range33_owner.sh")',
                 '("range33.py","select37.py","select37_owner.sh")')
        src=edit(src,'candidate="NZ"', 'candidate="selective NZ",'
                 ' active={str(w):list(weights(w)) for w in (3584,4096)}')
        src=edit(src,'        p=npu.npu_format_cast(params[k].detach(),29)',
                 '''        if k not in weights(shapes["wq"][0]):
            packed[k]=params[k]
            continue
        p=npu.npu_format_cast(params[k].detach(),29)''')
        src=edit(src,'        before,key,after=w.data_ptr(),id(w),p.data_ptr()',
                 '''        if k not in weights(params["wq"].shape[0]):
            check(w is p and npu.get_npu_format(w)==2,"protected "+k)
            continue
        before,key,after=w.data_ptr(),id(w),p.data_ptr()''')
        src=edit(src,"roundtrips=len(WEIGHTS),parameter_replacements=len(WEIGHTS)",
                 'roundtrips=len(weights(shapes["wq"][0])),parameter_replacements=len(weights(shapes["wq"][0]))')
        src=edit(src,'s["parameter_replacements"]==4',
                 's["parameter_replacements"]==len(weights(ti.shapes(f["rows"],f["layer"])["wq"][0]))')
        src=edit(src,'roundtrips=64,parameter_replacements=64',
                 'roundtrips=sum(s["roundtrips"] for v in docs for s in v["frames"]),'
                 'parameter_replacements=sum(s["parameter_replacements"] for v in docs for s in v["frames"])')
    elif mode=="chain":
        src=edit(src,'MODES=("c","g","gd","gdq","gdqo")','MODES=("c","goz")')
        src=edit(src,'stage="chain32"','stage="chain37"')
        src=edit(src,'return {**PINS,"chain32.py":sha(__file__)}',
                 'return {**PINS,"chain32.py":sha(__file__),"select37.py":sha(HERE/"select37.py"),'
                 '"select37_owner.sh":sha(HERE/"select37_owner.sh")}')
        src=edit(src,'def spec(src,policies):','def spec(src,policies,width):')
        src=edit(src,'29 if letter in name else src[k]',
                 '29 if name=="goz" and k in weights(width) else src[k]')
        src=edit(src,'    formats={arm:',
                 '    check(set(src.values())=={2} and policies=={"C":"c","Z":"goz"},"ND control")\n    formats={arm:')
        src=edit(src,'for k in KEYS.values()},policies))',
                 'for k in KEYS.values()},policies,expected["wq"][0]))')
        src=edit(src,'spec(s["captured"],cfg["policies"])',
                 'spec(s["captured"],cfg["policies"],shapes["wq"][0])')
        src=edit(src,'choices=MODES,default="g"','choices=MODES,default="c"')
        src=edit(src,'choices=MODES,default="gdqo"','choices=MODES,default="goz"')
    else:
        src=edit(src,'    return active, protected',
                 '''    selected = [x for x in active if x[1] in ("o","g","qz")]
    protected += [x for x in active if x[1] in ("q","d")]
    check(len(selected)==173 and len(protected)==131, "selective scope")
    return selected, protected''')
    return src.encode()


if __name__=="__main__":
    mode=sys.argv.pop(1)
    parent=HERE/{"range":"range33.py","chain":"chain32.py"}[mode]
    code=render(mode,parent.read_bytes())
    exec(compile(code,str(parent),"exec"),dict(__name__="__main__",__file__=str(parent),weights=weights))
