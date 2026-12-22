"""Offline SmoothGEMM output/K tiling search with fixed K order and group 4."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import xy_more30 as more

PARENT = "780af6231a3c3c02abda7b1f55945f3217db45ab4212ee257058a9167ae344ad"
# One change at a time from the fastest measured K128 family.
TILES = {"k256": (128,128,256), "n256": (128,256,128), "m256": (256,128,128)}


def variants():
    parent = more.choices(Path(__file__).with_name(more.FILE).read_bytes())["full"]
    if sha256(parent.encode()).hexdigest() != PARENT:
        raise ValueError("unapproved K128 parent")
    for tag, tile in TILES.items():
        if 5120 % tile[2] or any(n % tile[1] for n in (3584,4096)):
            raise ValueError("uncovered N/K tail")
        src = more.replace(parent, "TILE = (128, 128, 128)", f"TILE = {tile}")
        compile(src, tag, "exec")
        yield tag, src.encode()


def build(path):
    path.mkdir(mode=0o700,parents=False,exist_ok=False)
    out={}
    for tag, data in variants():
        child=path/tag
        child.mkdir(mode=0o700)
        with (child / more.FILE).open("xb") as f:
            f.write(data)
        out[tag]=sha256(data).hexdigest()
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("destination",type=Path)
    print(json.dumps(build(cli.parse_args().destination),sort_keys=True))
