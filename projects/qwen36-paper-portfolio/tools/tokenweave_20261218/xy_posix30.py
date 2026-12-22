"""Run the pinned CRC adapter with the real Linux lock helper imported."""
import hashlib
from pathlib import Path
import runpy
import sys


def bind(plugin):
    import fcntl
    root=plugin.resolve(strict=True)
    lib=root/"evo_optimization/src"
    sys.path[:0]=[str(root),str(lib)]
    from campaign_foundation import state, _fcntl_compat as compat
    for mod,expected in [(state,"790db052b7efca29d4195af1538e2f3eef016e81e7ce9fa764e8848de580c8a2"),
                         (compat,"b3eeeb4532785b2b7428fab4d986b85e0729eba0d23a7b29c5cb1f6126a4d76c")]:
        path=Path(mod.__file__).resolve()
        if not path.is_relative_to(lib) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise RuntimeError("unapproved CRC lock helper version")
    if state.fcntl is not fcntl or compat.fcntl is not fcntl or sys.platform!="linux":
        raise RuntimeError("POSIX locking required")
    # The upstream state.py imported this name only inside except ImportError.
    if not hasattr(state,"try_campaign_locks"):
        state.try_campaign_locks=compat.try_campaign_locks
    if state.try_campaign_locks is not compat.try_campaign_locks:
        raise RuntimeError("unexpected campaign lock binding")


if __name__=="__main__":
    bind(Path(sys.argv[sys.argv.index("--plugin")+1]))
    runpy.run_path(str(Path(__file__).with_name("xy_crc30.py")),run_name="__main__")
