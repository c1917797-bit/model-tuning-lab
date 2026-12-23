"""Materialize only the reviewed local sources for the S30 CRC driver."""
import hashlib
from pathlib import Path
import json

CANDIDATES=(("m64div",64,True),("m64mul",64,False),("m128div",128,True))


def variants(src):
    if src.count("TILE = (64, 64, 64)")!=1 or src.count("USE_DIV = True")!=1:
        raise ValueError("ambiguous Triton template")
    for name,height,div in CANDIDATES:
        text=src.replace("TILE = (64, 64, 64)",f"TILE = ({height}, 64, 64)")
        text=text.replace("USE_DIV = True",f"USE_DIV = {div}")
        yield name,text


def sources(base):
    src=(base/"coda83.py").read_text(encoding="utf-8")
    choices={"native":(base/"native83.py").read_text(encoding="utf-8"),**dict(variants(src))}
    pins={}
    for name,text in choices.items():
        dest=base/"src"/name
        dest.mkdir(mode=0o700,parents=True,exist_ok=False)
        compile(text,name,"exec")
        data=text.encode("utf-8")
        with (dest/"xy_linear30.py").open("xb") as f:
            f.write(data)
        pins[name]=hashlib.sha256(data).hexdigest()
    if len(set(pins.values()))!=len(choices):
        raise ValueError("unidentifiable candidate")
    return pins


if __name__=="__main__":
    print(json.dumps(sources(Path(__file__).resolve().parent),sort_keys=True))
