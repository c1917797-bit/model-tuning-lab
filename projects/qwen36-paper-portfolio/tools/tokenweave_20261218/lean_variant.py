"""Build or recheck a private, standalone Q32/Q64 lean TokenWeave launcher.

Read-only with respect to the repository, model, installed packages and owners.
Always use a new child of D beside pressure02. Run the generated scripts only
inside the existing MAIN admission protocol. See LEAN_VARIANT.md.
"""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "6c549836bb778e0d3c8370632d13bd8f3cfa7588"
# SHA-256 of Git blob payloads, using LF even in a Windows checkout.
PINS = {
    "tw_capture.py": "ea86d3b93fb8a5bbde129e8adb4491367b7effbee9fc31a9ffee27c76634f000",
    "tw_stream.py": "883b933b7f85e8cef6cc87a3ca3eace4938a0da3954631e5571cb72e93aac60a",
    "tw_live.py": "dacca55148ad9e2ee0e83ccbb2c92ce5006fe773bdc4edbe8789dca76a259184",
    "audit_live.py": "443f032253ecf50ea5f6a27441a0a95b019dc1213db028abb89a8e5298a285fc",
    "q64_live.py": "e9ef7e1246205484079430fcc53853081249a606dd7e57cb6b6790748e7680f9",
    "q64_audit.py": "4d91224c28c40eee0e5d59e54bf9ad5aa157847ddef361b8bb9f7625a2f547e4",
    "verify.json": "dd7d6cbcef0daf7e37a1c7bfb554a7f8f25b65a6adb8e2ab287f02d7729dd734",
    "measure.json": "314397c9718642b31533c0c8b71b8776c09534c73239aafed9ec4743720bd605",
    "mp_run.py": "72a7e1d54dc00076aa1e3f2f1a02c0ee5e19c804942367c532de3c10165ccfca",
    "audit_mix.py": "57cfb655aa8303a4919bba4cff0f4acdacda548c94ca31fdac82643a2cd476e4",
}
# New source pinned separately. It did not exist in BASE.
LEAN = "fcff232d19454aac441dd0b84971637713ab8afda2415c99a2fe2aec474519ef"
FILES = ["tw_live.py", "tw_stream.py", "tw_capture.py", "tw_lean.py"]
MANIFEST = "LEAN_VARIANT.json"


def need(ok, what):
    if not ok:
        raise ValueError(what)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_pin(path, pin):
    need(path.is_file() and not path.is_symlink(), "invalid source "+str(path))
    data = path.read_bytes().replace(b"\r\n", b"\n")
    need(digest(data) == pin, "source drift "+str(path))
    return data.decode("utf-8")


def replace(text, old, new):
    need(text.count(old) == 1, "anchor drift "+old)
    return text.replace(old, new)


def render(source, lean, restore, buffers, verify_buffers=16):
    need(restore in ("copy", "select"), "RESTORE must be copy or select")
    need(all(type(v) is int and v > 0 for v in (buffers,verify_buffers)), "positive buffer counts")
    source = Path(source)
    raw = {}
    for name,pin in PINS.items():
        path = source/name
        if name in ("mp_run.py","audit_mix.py") and not path.exists():
            path = source.parent/"mixed_q38_20261218"/name
        raw[name] = read_pin(path,pin)
    raw["tw_lean.py"] = replace(
        read_pin(Path(lean),LEAN),
        'RESTORE = os.getenv("Q38_TW_RESTORE", "copy")',
        'if "Q38_TW_RESTORE" in os.environ:\n'
        '    raise ValueError("unapproved restore environment override")\n'
        f'RESTORE = "{restore}"')
    src = replace(raw["tw_live.py"], "import tw_stream as flow",
                  "import tw_capture as capture_source\nimport tw_lean as flow")
    src = replace(src, "size=n*5120*2*(3+3+3+2+4+1)", f"size=n*5120*2*{verify_buffers}")
    src = replace(src, "size=min(8064,self.max_num_tokens)*5120*2*11",
                  f"size=min(8064,self.max_num_tokens)*5120*2*{buffers}")
    count = f"({verify_buffers} if verify else {buffers})"
    raw["tw_live.py"] = replace(src, "core=sha(flow.__file__),pid=os.getpid()",
        "core=sha(flow.__file__),pid=os.getpid(),\n"
        "                                  reference=sha(flow.reference.__file__),\n"
        "                                  capture=sha(capture_source.__file__),\n"
        f"                                  restore=flow.RESTORE,buffers={count}")
    raw["q64_live.py"] = replace(raw["q64_live.py"], "FILES = "+json.dumps(FILES[:-1]),
                                "FILES = "+json.dumps(FILES))
    for mode in ("verify","measure"):
        spec = json.loads(raw[mode+".json"])
        need(spec == {"plugins":[dict(key="q38_weave",module="tw_live",files=FILES[:-1],
                     env={"Q38_WEAVE_DIR":"$TRACE","Q38_WEAVE_MODE":mode})]}, "spec drift")
        spec["plugins"][0]["files"] = FILES
        raw[mode+".json"] = json.dumps(spec,separators=(",",":"))+"\n"
    raw["audit_live.py"] = replace(raw["audit_live.py"],
           'set(pins)=={"tw_live.py","tw_stream.py","tw_capture.py"}',
           'set(pins)==set('+json.dumps(FILES)+')')
    raw["q64_audit.py"] = replace(raw["q64_audit.py"],
           '    check(mode in ("verify", "measure") and hits, "mode or empty selection")',
           '    check(set(pins)==set('+json.dumps(FILES)+'),"plugin inventory")\n'
           '    check(mode in ("verify", "measure") and hits, "mode or empty selection")')
    # Both auditors bind the actual module bytes loaded by every worker.
    for name in ("audit_live.py","q64_audit.py"):
        raw[name] = replace(raw[name], 'head["core"]==pins["tw_stream.py"]',
            'head["core"]==pins["tw_lean.py"]\n'
            '              and head["reference"]==pins["tw_stream.py"]\n'
            '              and head["capture"]==pins["tw_capture.py"]\n'
            f'              and head["restore"]=="{restore}" and head["buffers"]=={count}')
    result = {k:v.encode("utf-8") for k,v in raw.items()}
    for name, data in result.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    manifest = dict(base=BASE,source_sha256=PINS,lean_source_sha256=LEAN,
                    generator_sha256=digest(Path(__file__).read_bytes().replace(b"\r\n",b"\n")),
                    restore=restore,verify_buffers=verify_buffers,measure_buffers=buffers,
                    files={k:digest(v) for k,v in result.items()})
    result[MANIFEST] = (json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode("utf-8")
    return result


def materialize(output, files, create):
    output = Path(output)
    if create:
        output.mkdir(mode=0o700,parents=False,exist_ok=False)
        # Write the manifest last. An interrupted directory can never pass check.
        for name,data in files.items():
            with (output/name).open("xb") as f:
                f.write(data)
    need(output.is_dir() and not output.is_symlink(), "invalid output")
    for name,data in files.items():
        path = output/name
        need(path.is_file() and not path.is_symlink() and path.read_bytes()==data, "output drift "+name)
    extra = {p.name for p in output.iterdir() if p.name not in files and
             (p.is_symlink() or p.is_dir() or p.suffix in (".py", ".pyc", ".pyd", ".so", ".pth"))}
    need(not extra, "unexpected import or directory "+repr(sorted(extra)))
    return json.loads(files[MANIFEST])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("build","check"))
    parser.add_argument("--source",type=Path,default=HERE)
    parser.add_argument("--lean",type=Path,default=HERE/"tw_lean.py")
    parser.add_argument("--output","--out",type=Path,required=True)
    parser.add_argument("--restore",choices=("copy","select"),required=True)
    parser.add_argument("--buffers",type=int,required=True,help="measure startup reserve in 8064 x 5120 BF16 tensors")
    parser.add_argument("--verify-buffers",type=int,default=16,help="verify startup reserve, originally 16")
    a=parser.parse_args()
    files=render(a.source,a.lean,a.restore,a.buffers,a.verify_buffers)
    manifest=materialize(a.output,files,a.action=="build")
    print(json.dumps(dict(output=str(a.output.resolve()),manifest_sha256=digest(files[MANIFEST]),
                          **manifest),sort_keys=True))


if __name__=="__main__":
    main()
