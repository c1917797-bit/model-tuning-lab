"""Build the bounded-send diagnostic using the unchanged S234 arm protocol."""
from hashlib import sha256
from pathlib import Path
import sys


def controller(src):
    if sha256(src).hexdigest()!="a44724497c17dfb9563290d2bc61f2790431ee359b03007b9be5f8670d64711d":
        raise ValueError("unexpected S234 controller")
    s=src.decode().replace("split234","bound235").replace("control234.py","control235.py")
    s=s.replace("S234-split-final-byte","S235-bounded-buffer").replace("tw234-claim","tw235-claim")
    return s.replace("    window=q.guard(pin)",'''    if act=="collect":
        previous=q.E/"tw202-pairs.split234.RStI4PXv"
        boundary=read(previous/"terminal.json")
        check(digest(previous/"launch.sha256")=="689c045820e32d0699054c563a5fef60e170600976eb4f08ca8131bc041f92a6"
              and boundary["last"] in ("a2","b1") and not boundary["stable"],"no repeat after success")
    window=q.guard(pin)''')


if __name__=="__main__":
    with Path(sys.argv[2]).open("x") as f:
        f.write(controller(Path(sys.argv[1]).read_bytes()))
