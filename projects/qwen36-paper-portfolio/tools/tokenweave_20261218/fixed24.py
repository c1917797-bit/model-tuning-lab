"""Native replay with mixed single-row support and an isolated FLA observer.

The original launch and observation code are immutable. Use this file for
both corrected launches and audits. 'compare' and 'plan' use compare24 CLI.
"""
import json
from pathlib import Path
import sys
import compare24 as comp
import state24 as st
import native24
from state24 import p,check,digest,private

HERE=Path(__file__).resolve().parent
REQUIRED={**comp.PINS,"compare24.py":"18a8b3b7415d805bdf8e0f70474c8aa7cbbc3d4e4498afbf7013935b877b9e46"}


def configure():
    for k,v in REQUIRED.items():
        check(digest(HERE/k)==v,"state replay source "+k)
    tail=HERE/"isolate24_fx.py"
    source=p.blob
    def load(path,*args,**kw):
        raw=source(path,*args,**kw)
        if path==HERE/"state24_fx.py":
            raw+=b"\n"+source(tail)
        return raw
    p.blob=load
    st.setup=private(st.setup,__file__=__file__)
    comp.PINS=dict(REQUIRED,**{tail.name:digest(tail),"fixed24.py":digest(__file__)})


def main():
    configure()
    if sys.argv[1]=="compare":
        del sys.argv[1]
        comp.main()
    else:
        check(sys.argv[1] in ("run","audit","plan"),"bad command")
        private(st.main,audit=native24.audit)()


if __name__=="__main__":
    main()
