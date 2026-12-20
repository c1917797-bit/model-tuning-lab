"""Repeat the native Q64 order, accounting for logged whole-group layout bypasses."""
from hashlib import sha256
from pathlib import Path
import sys
import stack_order22 as ordered

HERE=Path(__file__).resolve().parent
PAPER=HERE if (HERE/"stack_layout22.py").exists() else HERE.parent/"tw22paper"
sys.path.insert(0,str(PAPER))
try:
    import stack_layout22 as supplemental
finally:
    sys.path.pop(0)
ordered.check(sha256(Path(supplemental.__file__).read_bytes()).hexdigest()==
              "b26c04378ea21bc96523d709f9f81cf070e8bd4b0ce8e301c1f31f5507ec9628",
              "layout supplement drift")
ordered.check(sha256(Path(ordered.__file__).read_bytes()).hexdigest()==
              "f0d334670c2b527c51d22635a9c6e4f63240b5a38a72d615768f3e2ffca79621",
              "order entry drift")


def coverage_file(path):
    if path.name=="tw22-sv64-coverage.json":
        ordered.check(path.is_file() and not path.is_symlink() and path.stat().st_size==0,
                      "expected original empty coverage file")
        path=path.with_name("tw22-sv64-layout.json")
        data=ordered.read(path)
        ordered.check(data["supplemental_layout_accounting"] is True and
                      data["source_sha256"]==ordered.digest(Path(supplemental.__file__)) and
                      data["numerical_credit_for_fallback"] is False,"supplement drift")
    return ordered.blob(path)


def entry():
    from types import SimpleNamespace
    check=ordered.check
    check(len(sys.argv)>2 and sys.argv[2]=="65536","Q64 only")
    # Keep actual launcher's identity in the service plan. No model changes.
    ordered.expected=ordered.private(ordered.expected,__file__=__file__)
    ordered._run=ordered.private(ordered.base.run,expected=ordered.expected)
    proxy=SimpleNamespace(check_worker=supplemental.check_worker,base=ordered.stack.base)
    ordered.receipts=ordered.private(ordered.receipts,stack=proxy)
    ordered.bind_prior=ordered.private(ordered.bind_prior,blob=coverage_file)
    ordered.main()


if __name__=="__main__":
    entry()
