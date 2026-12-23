"""Materialize only the reviewed local sources for the S30 CRC driver."""
import hashlib
from pathlib import Path
import json

from adapt129 import VARIANTS, render


def sources(base):
    choices={"native":(base/"native129.py").read_text(encoding="utf-8"),
             **{name:render(name) for name in VARIANTS}}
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
