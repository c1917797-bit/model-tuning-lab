"""S250: statically isolate a sealed wheel change. No plugin or model import."""
import ast
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess as sp
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[4]
PACKAGE = "projects/qwen36-paper-portfolio/plugin/q38_weave"
PINS = {
    "0.2.0": ("c4a9f52102facc1d0fc91fe451677f281dfe23d6",
              "044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f"),
    "0.2.1": ("73ccfb4eb7dc144f1c339ce9fa53cd4d5f4ec659",
              "fa3580638bbbad3f7f1d4d071dede8bba107485fcb0fabcd60d7852bed1eda93"),
}
SAME = ("pack38.py", "tw_capture.py", "tw_lean.py", "tw_stream.py", "vtc22.py")
MODULES = {"__init__.py", "tw_live.py", *SAME}
HELPER = "7033c71253ec186c1cf452ad7323f2bb68735d7c3cc060f41b63dc8e9742161d"
ENTRY = b"[vllm.general_plugins]\nq38_weave = q38_weave:register\n"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def wheel(raw, version):
    require(sha256(raw).hexdigest() == PINS[version][1], "wheel digest")
    prefix = f"q38_weave-{version}.dist-info/"
    metadata = {"WHEEL", "METADATA", "top_level.txt", "entry_points.txt", "RECORD"}
    with ZipFile(BytesIO(raw)) as z:
        names = {"q38_weave/" + f for f in MODULES} | {prefix + f for f in metadata}
        require(sorted(z.namelist()) == sorted(names), "wheel inventory")
        require(z.read(prefix + "entry_points.txt") == ENTRY, "plugin entry")
        return {f: z.read("q38_weave/" + f) for f in MODULES}


def snapshot(version, root=ROOT):
    def git(*args):
        return sp.check_output(["git", *args], cwd=root)

    rev, _ = PINS[version]
    name = f"{PACKAGE}/wheels/q38_weave-{version}-py3-none-any.whl"
    raw = (root/name).read_bytes()
    sources = wheel(raw, version)
    require(git("show", rev + ":" + name) == raw, "published package")
    prefix = PACKAGE + "/src/q38_weave/"
    tracked = git("ls-tree", "-r", "--name-only", rev, "--", PACKAGE + "/src").decode().splitlines()
    require(sorted(tracked) == sorted(prefix + f for f in MODULES), "source inventory")
    for f, data in sources.items():
        require(git("show", rev + ":" + prefix + f) == data, "source " + f)
    return sources


def replace_once(data, before, after):
    require(data.count(before) == 1, "expected one " + before.decode().strip())
    return data.replace(before, after)


def whitelist(old, new):
    require(set(old) == set(new) == MODULES, "module list")
    for f in SAME:
        require(old[f] == new[f], "unexpected change " + f)
    line = b'    print(f"q38_weave 0.2.1 max_model_len={limit} pid={os.getpid()} dir={path}", flush=True)\n'
    entry = replace_once(new["__init__.py"], line, line.replace(b"0.2.1", b"0.2.0"))
    require(entry == old["__init__.py"], "unexpected entry change")
    live = new["tw_live.py"]
    start = live.index(b"def _install_long_workspace(runner, torch):\n")
    end = live.index(b"def _install_stream(extended):\n")
    require(sha256(live[start:end]).hexdigest() == HELPER, "workspace helper drift")
    restored = replace_once(live[:start] + live[end:],
                            b"    elif extended:\n        _install_long_workspace(NPUModelRunner, torch)\n    else:\n",
                            b"    if not verify:\n")
    restored = replace_once(restored, b"buffers=(12 if extended and not verify else 6)",
                            b"buffers=(6 if verify else 6)")
    require(restored == old["tw_live.py"], "unexpected live change")


class Select(ast.NodeTransformer):
    """Fold only the four reviewed predicates. Leave tensor-dependent branches intact."""
    def __init__(self, extended, verify):
        predicates = {"verify": verify, "not verify": not verify, "extended": extended,
                      "extended and not verify": extended and not verify}
        self.known = {ast.dump(ast.parse(k, mode="eval").body): v for k, v in predicates.items()}

    def visit_If(self, node):
        key = ast.dump(node.test)
        node = self.generic_visit(node)
        if key not in self.known:
            return node
        return node.body if self.known[key] else node.orelse

    visit_IfExp = visit_If


def selected(live, extended, verify):
    stream, = [f for f in ast.parse(live).body
               if isinstance(f, ast.FunctionDef) and f.name == "_install_stream"]
    active = Select(extended, verify).visit(stream)
    names = {node.id for node in ast.walk(active) if isinstance(node, ast.Name)}
    route, = names.intersection({"profile_stream", "with_oracle_workspace", "_install_long_workspace"})
    buffers, = [node.value for node in ast.walk(active)
                if isinstance(node, ast.keyword) and node.arg == "buffers"]
    require(isinstance(buffers, ast.Constant), "dynamic buffers")
    return ast.dump(active), dict(route=route, buffers=buffers.value)


def compare(old, new):
    whitelist(old, new)
    paths = {}
    for limit in (33280, 66048):
        for mode in ("measure", "verify"):
            a, b = [selected(s["tw_live.py"], limit == 66048, mode == "verify") for s in (old, new)]
            changed = limit == 66048 and mode == "measure"
            require((a[0] != b[0]) == changed, "unexpected effective branch")
            paths[f"{limit}/{mode}"] = dict(stream_changed=changed, before=a[1], after=b[1])
    return dict(static_only=True, identical_modules=list(SAME), entry_change="version log",
                helper_sha256=HELPER, paths=paths, formal=False, accepted=False,
                timing_inherited=False, quality_inherited=False, state_proven=False)


def inspect(root=ROOT):
    result = compare(*(snapshot(v, root) for v in PINS))
    return dict(result, sources={v: dict(revision=r, wheel=h) for v, (r, h) in PINS.items()})


if __name__ == "__main__":
    print(json.dumps(inspect(), sort_keys=True))
