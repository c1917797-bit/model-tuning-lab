"""Bounded server-side API admission diagnostic. Use the same CLI as obs_entry.py, with a new MAIN owner."""
from pathlib import Path
from types import FunctionType

import obs_entry as base
from obs_entry import q64, options, setup
from q64_audit import digest, check

HERE = Path(__file__).resolve().parent
PINS = {
    "obs_entry.py":"7ecf7ddc0ef0f5e2f128665cd33a0ecab5a0645f556c849dc34a93fbb9371128",
    "tw_observe.py":"98c23b009a3acf48a10e667ee0edf218053981ca4433fdb11a9268f2a6b7310e",
    "audit_observe.py":"eb460aaa8eafe66306d4f8a4c7397c411ddc9e3412140309ff44f5b91a04e004",
    "free_compare.py":"aac0d79a2a4dcba595741bbcb295e3806f78865d07a4df8001cfb584c9896325",
    "q64_audit.py":"4d91224c28c40eee0e5d59e54bf9ad5aa157847ddef361b8bb9f7625a2f547e4",
    "q64_live.py":"e9ef7e1246205484079430fcc53853081249a606dd7e57cb6b6790748e7680f9",
    "tw_wave.py":"fcaf7fbba419f260da74be47feea9468a4be8e55ffe910fa40b89101fd478231",
}


def spec(role,length):
    for name,pin in PINS.items():
        check(digest(HERE/name)==pin,"source drift "+name)
    plugins = base.spec(role,length)
    plugins["plugins"].insert(1,dict(key="q38_wave",module="tw_wave",files=["tw_wave.py"],
                                     env={"Q38_WAVE":"$TRACE"}))
    return plugins


def private(fn,**bindings):
    """Reuse the original launch/audit code with isolated name bindings."""
    return FunctionType(fn.__code__,dict(fn.__globals__,**bindings),fn.__name__,
                        fn.__defaults__,fn.__closure__)


expected = private(base.expected,spec=spec,SOURCES={**base.SOURCES,**PINS},__file__=__file__)
run = private(base.run,expected=expected)
main = private(base.main,expected=expected,run=run)


if __name__=="__main__":
    main()
