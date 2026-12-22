"""Build/check a Q32-only contiguous deployment with S38 resident weights.

python3 -B port58.py build "$D/tw26c32" "$D/tw58c32"
python3 -B port58.py check "$D/tw26c32" "$D/tw58c32"
python3 -B port58.py coverage "$D/tw26c32" "$D/tw58c32" --reports OWNER LIVE VTC

The last two arguments are the unmodified stdout files from audit_live.py
and vtc22_audit.py. Coverage alone never certifies a numerical or timing run.
"""
import argparse
import ast
import json
from hashlib import sha256
from pathlib import Path
from types import ModuleType

MANIFEST = "LEAN_VARIANT.json"
PARENT = "b3955acc1a0ad7c981bca1f34d300b3122612b4441e822912c431fee11bb6ccc"
OLDLIVE = "624564fae96513708fa07ebf835788212a913e8119220a21ce8ec56fd242d705"
VTC32 = "6a26567806c2e38f15f535ffdf678994b64a988ab3fc19041cc6742a7d20dc43"
VTC64 = "6d0f6a53b28918d5c0804369dfc947c5c854e3a8e401683d3b3ce33bb5a0188c"
OLD64 = "5dfcdb20b1c5b12059065e00164cdc54da4adbbf50dca51bdfba38afdcade366"
DONOR = "tw38-oracle.PYEzbwtI"
S38LIVE = "c4e35f336cbabc98eb58ef8f503f093b8ba85c97dea2c82abadbb1923fa5049d"
PACKER = "f09b086534b5e8106b3f402c9be6f323c75ce5b9b9c2bd3f427a6dd97fea488b"
LIVE = "dbb710d6f67b27c6bb2fa89802a474bcb3b0883a645f4cda03a3623d865b5e17"
SITE = {"tw_live.py": LIVE,
        "tw_stream.py": "883b933b7f85e8cef6cc87a3ca3eace4938a0da3954631e5571cb72e93aac60a",
        "tw_capture.py": "ea86d3b93fb8a5bbde129e8adb4491367b7effbee9fc31a9ffee27c76634f000",
        "tw_lean.py": "edaae217daf4f2200a3e02653603c16b3034d642415daeab34ab099aa2df2e2a",
        "vtc22.py": VTC32}
FILES = set(SITE) | {"audit_live.py", "audit_mix.py", "measure.json", "mp_run.py",
                     "verify.json", "vtc22_audit.py"}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def read(path, pin=None):
    need(path.is_file() and not path.is_symlink(), "invalid file " + str(path))
    data = path.read_bytes()
    need(pin is None or digest(data) == pin, "file drift " + str(path))
    return data


def folder(path):
    need(not path.is_symlink() and path.is_dir(), "invalid directory " + str(path))
    return path.resolve(strict=True)


def embedded(live):
    need(digest(live) == LIVE, "Q32 S38 source drift")
    values = {}
    for node in ast.parse(live).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = getattr(node.targets[0], "id", None)
            if name in ("_PACK38", "_SHA38"):
                need(name not in values, "duplicate loader")
                values[name] = ast.literal_eval(node.value)
    need(values["_SHA38"] == digest(values["_PACK38"]) == PACKER, "resident loader drift")
    return values["_PACK38"]


def render(parent):
    parent = folder(parent)
    need(parent.name == "tw26c32", "expected sealed Q32 C parent")
    doc = json.loads(read(parent/MANIFEST, PARENT))
    need(set(doc["files"]) == FILES and doc["files"]["tw_live.py"] == OLDLIVE and
         doc["route26"] == "contiguous" and doc["ba_order"] == "logical" and
         doc["restore"] == "select" and doc["tri21_k"] == "((n+576)//1152)*384" and
         doc["tri21_piece_rows"] == ["k", "k", "n-2*k"] and doc["tri21_gdn"] is False and
         doc["measure_buffers"] == doc["verify_buffers"] == 6 and
         doc["measure_host_depth"] == 2 and doc["internal_residual_edges"] == 62 and
         doc["alt22_actual_input_checks_per_verified_step"] == 189, "Q32 route drift")
    files = {k: read(parent/k, pin) for k, pin in doc["files"].items()}
    for mode in ("measure", "verify"):
        plugin = dict(key="q38_weave", module="tw_live", files=list(SITE),
                      env={"Q38_WEAVE_DIR": "$TRACE", "Q38_WEAVE_MODE": mode})
        need(json.loads(files[mode+".json"]) == {"plugins": [plugin]}, "plugin inventory")

    # Before and after S38 the only permitted difference between the two
    # lengths' live code is its VTC binding. Never execute the donor.
    old, a, b = files["tw_live.py"], VTC32.encode(), VTC64.encode()
    need(old.count(a) == 1 and digest(old.replace(a, b)) == OLD64, "unrelated parents")
    donor = folder(folder(parent.parent/DONOR)/"site")
    source = read(donor/"tw_live.py", S38LIVE)
    need(source.count(b) == 1 and a not in source, "unexpected S38 VTC binding")
    new = source.replace(b, a)
    need(new.replace(a, b) == source and b not in new and b"_VTC22_FULL48" not in files["vtc22.py"],
         "Q64 guard leakage")
    embedded(new)
    compile(new, "<tw_live.S58>", "exec")
    files["tw_live.py"] = new
    pins = {k: digest(v) for k, v in files.items()}
    need({k for k in pins if pins[k] != doc["files"][k]} == {"tw_live.py"} and
         {k: pins[k] for k in SITE} == SITE, "Q32 plugin drift")
    doc.update(files=pins, parent58=PARENT, source38=S38LIVE, loader38=PACKER,
               scope="Q32 resident diagnostic only, pending independent numerical review",
               generator58=digest(read(Path(__file__)).replace(b"\r\n", b"\n")))
    files[MANIFEST] = (json.dumps(doc, sort_keys=True, indent=2)+"\n").encode()
    return files


def deploy(parent, out, create=False):
    files = render(parent)
    # audit_live.py locates pressure02 through the sibling directory.
    need(not out.is_symlink() and out.name not in ("", ".", "..") and
         out.resolve().parent == parent.resolve().parent and out.resolve() != parent.resolve(),
         "target must be a new sibling of tw26c32")
    if create:
        out.mkdir(mode=0o700)
        for k, data in files.items():
            with (out/k).open("xb") as f:
                f.write(data)
    site = folder(out)
    for k, data in files.items():
        need(read(site/k) == data, "deployment mismatch " + k)
    for p in site.iterdir():
        need(p.name in files or (p.is_file() and not p.is_symlink() and
             (p.suffix in (".json", ".evidence") or p.name.endswith("-exit"))),
             "unexpected deployment entry " + p.name)
    return dict(json.loads(files[MANIFEST]), manifest_sha256=digest(files[MANIFEST]))


def module(path, data):
    mod = ModuleType(path.stem)
    mod.__file__ = str(path)
    exec(compile(data, str(path), "exec"), vars(mod))
    return mod


def resident(owner, pids, mode, live):
    need(mode in ("verify", "measure") and len(pids) == len(set(pids)) == 4 and
         all(type(i) is int and i > 0 for i in pids), "four projection worker PIDs")
    root = folder(folder(folder(owner)/"candidate")/"q38_resident38")
    paths = [root/f"rank-{i}.json" for i in range(4)]
    need(set(root.iterdir()) == set(paths), "resident inventory")
    pack = module(Path("pack38.py"), embedded(live))
    ranks = []
    for rank, path in enumerate(paths):
        data = read(path)
        doc = json.loads(data)
        need(all(type(doc[k]) is int for k in ("rank", "physical", "pid")) and
             (doc["rank"], doc["physical"], doc["pid"], doc["mode"], doc["source"], doc["packer"])
             == (rank, rank+2, pids[rank], mode, LIVE, PACKER), "resident identity")
        pack.verify_receipt(doc)
        need(doc["weights"] == doc["exact_roundtrips"] == 173 and
             doc["role_counts"] == dict(o=63, g=63, qz=47, d=0, q=0) and
             len(doc["protected_formats"]) == 131, "resident role coverage")
        ranks.append(dict(rank=rank, physical=rank+2, pid=pids[rank], sha256=digest(data),
                          proof_sha256=doc["proof_sha256"], memory=doc["memory"],
                          exact_roundtrips=doc["exact_roundtrips"]))
    return ranks


def coverage(parent, out, owner, projection, direct):
    doc = deploy(parent, out)
    path = folder(parent.resolve().parent/"tw22paper")/"cross26_build.py"
    source = read(path).replace(b"\r\n", b"\n")
    need(digest(source) == doc["cross26_builder"], "coverage helper drift")
    proof = module(path, source).coverage(doc, owner, projection, direct)
    ranks = resident(owner, proof["pids"], proof["mode"], read(out/"tw_live.py", LIVE))
    verify = proof["mode"] == "verify"
    steps = proof["selector_eligible_steps_per_rank"]
    need(proof["direct_calls"] > 0 and proof["verified_calls"] ==
         (proof["direct_calls"] if verify else 0), "direct-write coverage")
    return dict(proof, manifest_sha256=doc["manifest_sha256"], ranks=ranks,
                live=LIVE, packer=PACKER, exact_roundtrips=4*173,
                nd_restores_inferred=4*173*steps if verify else 0,
                numerical_gate_passed=False, performance_credit=False, formal=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("build", "check", "coverage"))
    cli.add_argument("parent", type=Path)
    cli.add_argument("target", type=Path)
    cli.add_argument("--reports", nargs=3, type=Path)
    args = cli.parse_args()
    if (args.action == "coverage") != bool(args.reports):
        cli.error("coverage requires --reports OWNER LIVE VTC")
    if args.reports:
        result = coverage(args.parent, args.target, *args.reports)
    else:
        doc = deploy(args.parent, args.target, args.action == "build")
        result = dict(manifest_sha256=doc["manifest_sha256"], site=SITE, packer=PACKER,
                      parent=PARENT, donor=S38LIVE, formal=False, numerical_gate_passed=False)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
