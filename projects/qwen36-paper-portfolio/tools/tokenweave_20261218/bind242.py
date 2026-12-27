"""Bind isolated S235 helpers to the candidate release. Never edit a sealed launch."""
from hashlib import sha256
from pathlib import Path
import sys

WHEEL="fa3580638bbbad3f7f1d4d071dede8bba107485fcb0fabcd60d7852bed1eda93"
OLD="044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f"
BASE={
    "long174.py":"6fe5b8cfa271f31d529985da1516f5bae6f8ea4e4aa18dec862a5c0679e0621d",
    "deploy183.py":"d3a3dd166198191889af90737ba53f3b4157ad6b4ba07cb0d48fbfaee942115b",
    "ranks173.py":"84618ec5db523fcd1b1a3047b04eb1a58968d9a5dc57086efde6a12d96d02326",
    "control230.py":"9621e154c309912edb331946cc6ea083d7e21a8b162685e8b13073155268dea1",
}


def bind(src,dst):
    if (src.name!="tw202-pairs.bound235.mTmLt88T" or dst.parent!=src.parent
            or not dst.name.startswith("tw202-pairs.clean242.") or (dst/"launch.sha256").exists()):
        raise ValueError("unsealed copy required")
    if sha256((dst/"q38_weave-0.2.1-py3-none-any.whl").read_bytes()).hexdigest()!=WHEEL:
        raise ValueError("wheel")
    for name,pin in BASE.items():
        raw=(src/name).read_bytes()
        if sha256(raw).hexdigest()!=pin:
            raise ValueError(name)
        data=raw.decode()
        if name!="control230.py":
            data=data.replace("0.2.0","0.2.1").replace(OLD,WHEEL)
            data=data.replace('t.d/"tw171-wheel.YYxI0pgH/site"','Path(__file__).resolve().parent/"site"')
        if (dst/name).is_symlink() or (dst/name).samefile(src/name):
            raise ValueError("alias")
        (dst/name).write_text(data)


if __name__=="__main__":
    bind(*[Path(p).resolve(strict=True) for p in sys.argv[1:]])
