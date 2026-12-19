"""Q64-only service admission diagnostic using the pinned select depth-two deployment."""
from pathlib import Path
import json
from types import SimpleNamespace

import wave_entry as wave
from wave_entry import base, private, q64
from q64_audit import digest, check, read

HERE = Path(__file__).resolve().parent
VARIANT = "db3f0d65fe1d5dcf3e7baf661d3cbba309aadf1fd214412cfb60ecaa4964dd09"
CONTROL = {
    "wave_entry.py":"d632bf4946b76797b25df9c6c1ebabb1e9e47f222a50f241ebf84e0bffcc0ff5",
    "audit_wave.py":"217ac120cf73eb06e99174f601760f5e2162d56b836e6205493885b8fb45157b",
}
TW = ("tw_live.py","tw_stream.py","tw_capture.py","tw_lean.py")
COMMON = ("tw_wave.py","tw_observe.py","tw_capture.py")


def variant(folder):
    def checked(name,pin):
        path = folder/name
        check(not path.is_symlink() and path.is_file() and digest(path)==pin,
              "depth-two file drift "+name)
        return path
    check(not folder.is_symlink(),"variant symlink")
    doc = read(checked("LEAN_VARIANT.json",VARIANT))
    check(doc["restore"]=="select" and doc["measure_host_depth"]==2
          and doc["measure_buffers"]==doc["verify_buffers"]==6,"wrong depth, restore or reserve")
    for name,pin in doc["files"].items():
        checked(name,pin)
    pins = doc["files"]
    check(pins["tw_stream.py"]==base.SOURCES["tw_stream.py"] and
          pins["tw_capture.py"]==base.SOURCES["tw_capture.py"] and
          pins["tw_live.py"]=="4d1633f04ff3acb3a90685ab75d6d0a767c4d87b5c51134dfa9fd0468332a1be",
          "wrong mixed implementation")
    return pins


class Sources:
    """Read the three extra TW modules solely from the pinned sibling directory."""
    def __init__(self,folder):
        self.folder = folder

    def __truediv__(self,name):
        check(name in COMMON or name in TW,"unknown source")
        return (HERE if name in COMMON else self.folder)/name


def spec(role,length):
    check(length==65536,"this intervention is Q64 only")
    for name,pin in CONTROL.items():
        check(digest(HERE/name)==pin,"common wave entry changed "+name)
    doc = wave.spec(role,length)
    if role=="Bobs":
        candidate = doc["plugins"][-1]
        check(candidate["key"]=="q38_weave" and candidate["env"]["Q38_WEAVE_MODE"]=="measure",
              "unexpected candidate")
        candidate["files"].append("tw_lean.py")
    return doc


def configure(ctx,folder):
    check(ctx.length==65536,"Q64 required")
    ctx.variant = folder
    ctx.variant_pins = variant(folder)
    ctx.mp = SimpleNamespace(stage=private(ctx.mp.stage,HERE=Sources(folder)))
    return ctx


def setup(helpers,length,frozen):
    check(length==65536,"use wave_entry for Q32")
    folder = helpers.resolve(strict=True).parent/"tw19depth6"
    return configure(base.setup(helpers,length,frozen),folder)


def expected(ctx,root,role,port):
    artifact = {k:ctx.variant_pins[k] for k in TW}
    render = private(base.expected,spec=spec,SOURCES={**wave.PINS,**artifact},__file__=__file__)
    plan,files = render(ctx,root,role,port)
    argv = plan["argv"]
    check(argv.count("--gpu-memory-utilization")==1 and
          argv[argv.index("--gpu-memory-utilization")+1]=="0.94" and
          argv[argv.index("--max-model-len")+1]=="66048","memory or context changed")
    hashes = plan["plugin_hashes"]
    check(set(hashes)==set(COMMON).union(TW if role=="Bobs" else ()) and
          all(hashes[k]==wave.PINS[k] for k in ("tw_wave.py","tw_observe.py")),
          "private site contents")
    plan.update(depth_source=VARIANT if role=="Bobs" else None,
                wave_entry_sha=CONTROL["wave_entry.py"])
    return plan,files


def options(parser):
    parser.add_argument("length",type=int,choices=(65536,))
    parser.add_argument("--helpers",type=Path,required=True)
    parser.add_argument("--frozen",type=Path,required=True)


run = private(base.run,expected=expected)
main = private(base.main,setup=setup,options=options,run=run,expected=expected)


if __name__=="__main__":
    main()
