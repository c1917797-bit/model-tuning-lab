"""Audit MAIN metadata and the separate recursive rank manifest together.

Only the read-only, hash-pinned audit functions are adapted. MAIN's closed()
still validates the nine stock entries. The external receipt, emitted before
postprocessing, must additionally bind the exact inventory and all rank bytes.
"""
from pathlib import Path
import inspect
import sys
import slot24
import strict24
from state24 import digest,check

HERE=Path(__file__).resolve().parent
PINS={"slot24":"05ffa27036c681300112374857022bc1cdaeb035c5044e51a4553f50c9ea370a",
      "strict24":"8871fa28420ca979d88b0dce379f5d310f7560de78a91e70b2cbfd83c99e8232"}


def inventory(root,pin):
    check(not root.is_symlink() and root.is_dir(),"owner directory")
    manifest=HERE/(root.name+".evidence")
    check(not manifest.is_symlink() and digest(manifest)==pin,"receipt SHA")
    paths=set()
    for line in manifest.read_text().splitlines():
        sha,path=line.split("  ",1)
        p=root/path
        check(path.startswith("./") and ".." not in Path(path).parts and
              not p.is_symlink() and p.is_file() and p.resolve().is_relative_to(root) and
              p not in paths and digest(p)==sha,"receipt entry")
        paths.add(p)
    actual=set()
    for p in root.rglob("*"):
        check(not p.is_symlink(),"symlink")
        if p.is_file():
            actual.add(p)
    check(actual==paths and root/"SHA256SUMS" in paths and root/"exit_code" in paths,"inventory")
    return paths


def apply(module,pin):
    name=module.__name__
    check(digest(HERE/(name+".py"))==PINS[name] and
          Path(module.__file__).resolve()==HERE/(name+".py"),"audit source")
    src=inspect.getsource(module.audit)
    start=src.index("    files={")
    end=src.index("    check(opt.out.name",start)
    ns=dict(vars(module),inventory=inventory,inventory_pin=pin)
    exec(compile(src[:start]+"    files=inventory(opt.out.parent,inventory_pin)\n"+src[end:],
                 "<sealed audit and recursive inventory>","exec"),ns)
    return ns["audit"]


if __name__=="__main__":
    mode,receipt=sys.argv[1:3]
    del sys.argv[1:3]
    check(strict24.valid(receipt),"invalid receipt")
    if mode=="slot":
        import argparse,json
        cli=argparse.ArgumentParser()
        for name in ("plan","out"):
            cli.add_argument("--"+name,required=True,type=lambda s:Path(s).resolve(strict=True))
        cli.add_argument("--pin",required=True)
        doc=apply(slot24,receipt)(cli.parse_args())
        doc.update(receipt=receipt,manifest_adapter=digest(HERE/"manifest24.py"))
        print(json.dumps(doc,sort_keys=True,allow_nan=False))
    elif mode=="strict":
        raw=apply(strict24,receipt)
        def audit(opt):
            doc=raw(opt)
            doc.update(receipt=receipt,manifest_adapter=digest(HERE/"manifest24.py"))
            return doc
        strict24.audit=audit
        strict24.main()
    else:
        raise ValueError("specify slot or strict")
