"""Generate three mutually exclusive, source-pinned CRC ablations for the Q tail."""
from hashlib import sha256
from pathlib import Path
import argparse
import json

SOURCE="eaa50d40c9fae46034c17d347365044f07caee71006c807689afd694a0a56ac0"
FILE="xy_linear30.py"


def replace(text,a,b):
    if text.count(a)!=1:
        raise ValueError(f"source binding changed at {a!r}")
    return text.replace(a,b)


def choices(source):
    raw=source.replace(b"\r\n",b"\n")
    if sha256(raw).hexdigest()!=SOURCE:
        raise ValueError("unapproved GEMM source")
    base=replace(raw.decode(),"GROUP = 1","GROUP = 4")
    wide=replace(base,"TILE = (128, 128, 64)","TILE = (128, 128, 128)")
    # Each complete tile reads exactly its valid rows. Only the final
    # row tile uses selective reads. No extra M rows in global memory.
    line="        x = tl.load(X + i[:, None] * K + off[None, :], mask=good[:, None], other=0.0)"
    full=replace(wide,line,"""        if (im + 1) * BM <= M:
            x = tl.load(X + i[:, None] * K + off[None, :])
        else:
            x = tl.load(X + i[:, None] * K + off[None, :], mask=good[:, None], other=0.0)""")
    # Use one aligned, transposed block read of B. Avoid changing how
    # weights are stored, and keep the original sequential K iteration.
    ptr=replace(wide,line,"""        xp = tl.make_block_ptr(base=X, shape=(M,K), strides=(K,1),
                               offsets=(im*BM,it*BK), block_shape=(BM,BK), order=(1,0))
        x = tl.load(xp, boundary_check=(0,), padding_option="zero")""")
    ptr=replace(ptr,"        wt = tl.load(W + j[:, None] * K + off[None, :])",
                """        wp = tl.make_block_ptr(base=W, shape=(N,K), strides=(K,1),
                               offsets=(jn*BN,it*BK), block_shape=(BN,BK), order=(1,0))
        wt = tl.load(wp)""")
    return {"wide":wide,"full":full,"ptr":ptr}


def build(dst):
    options=choices(Path(__file__).with_name(FILE).read_bytes())
    dst.mkdir(mode=0o700,parents=False,exist_ok=False)
    hashes={}
    for name,value in options.items():
        compile(value,name,"exec")
        folder=dst/name
        folder.mkdir(mode=0o700)
        with (folder/FILE).open("xb") as f:
            f.write(value.encode())
        hashes[name]=sha256(value.encode()).hexdigest()
    return hashes


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("destination",type=Path)
    print(json.dumps(build(cli.parse_args().destination),sort_keys=True))
