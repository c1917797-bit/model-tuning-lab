"""Verify the five-file Q64 stack with the original independently pinned budget."""
from hashlib import sha256
from pathlib import Path
import sys
from types import ModuleType


BUDGET="75a494749b9f6b7ecf8c1fe884b03872c0e20cb9ff5bd30c5bf980ec831fa4a3"
LAUNCHER="c3eee4577cc272ca7d73d13637fb1a01c12f89930b204293e3ea6611b3d3a9d8"
AUDITOR="6dc3816af77b09a9f1fd21a724e68e11c7f5b65450fa159c93bb6a7cf15bd303"


def budget():
    path=Path(__file__).with_name("q64_budget21.py")
    raw=path.read_bytes()
    if path.is_symlink() or sha256(raw).hexdigest()!=BUDGET:
        raise ValueError("unapproved verify budget")
    # Independent globals. Receipt binds this file, which in turn pins the
    # whole budget source. Do not extend the earlier four/six-file ABI.
    runner=ModuleType("stack64_budget22_verify")
    runner.__file__=str(Path(__file__).resolve(strict=True))
    exec(compile(raw,str(path),"exec"),vars(runner))
    runner.ABI={LAUNCHER:(AUDITOR,)}
    return runner


if __name__=="__main__":
    if "--legacy" in sys.argv:
        raise SystemExit("stack requires a live verify receipt")
    budget().main()
