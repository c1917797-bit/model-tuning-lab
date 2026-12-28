"""Build a sealed S206 / S249 user-install check for the original 0.2.0 wheel.

Run from a fresh tw202-pairs.install338.* directory under the E2E root.
Installation does not access devices. Only the generated control338 collect
subcommand may apply for TP4, via S206's original MAIN and lease checks.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess as sp
import sys

PIN = "044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f"
SOURCE = "8f10598920f0bf346cca573f34c2b9045620d8bc29028e54df3954c8d74b9a24"
WD = Path.cwd()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rewrite(code, old, new):
    if old not in code:
        raise ValueError(old)
    return code.replace(old, new)


def init(tools):
    if not WD.name.startswith("tw202-pairs.install338.") or WD.resolve() != WD:
        raise ValueError("isolated path")
    template = WD.parent / "tw202-pairs.byqoKWRE"
    if sha(template / "launch.sha256") != SOURCE:
        raise ValueError("old plan")
    sp.run(["sha256sum", "--quiet", "-c", "launch.sha256"], cwd=template, check=True)
    for line in (template / "launch.sha256").read_text().splitlines():
        _, name = line.split("  ", 1)
        if name.endswith(".py") and Path(name).name == name:
            with open(name, "xb") as fp:
                fp.write((template / name).read_bytes())
    sys.path.insert(0, str(WD))
    import queue202 as q
    from deploy183 import files
    t = q.score.context(q.D, 32)
    t.unified = True
    payload = files(t)
    wheel = (tools / "../../plugin/q38_weave/wheels/q38_weave-0.2.0-py3-none-any.whl").resolve(strict=True)
    if sha(wheel) != PIN:
        raise ValueError("payload")
    env = json.loads(sp.check_output([t.original[0], "-B", "-c",
        "import os,json; print(json.dumps(dict(os.environ)))"], env=t.env, timeout=30))
    env.pop("PYTHONHOME", None)
    if any(n.startswith("Q38_WEAVE") for n in env):
        raise ValueError("custom plugin settings")
    venv = WD / "env"
    py = venv / "bin/python"
    sp.run([t.original[0], "-B", "-m", "venv", "--without-pip", "--system-site-packages", str(venv)],
           env=t.env, check=True)
    sp.run([str(py), "-B", "-m", "pip", "--disable-pip-version-check", "install", "--no-compile",
            "--no-deps", "--no-index", str(wheel)], env=env, check=True)
    site = venv / "lib/python3.12/site-packages"
    if any(sha(site / name) != want for name, want in payload.items()):
        raise ValueError("unexpected installed file")
    report = WD / "report.json"
    report.write_text(json.dumps(dict(wheel=PIN, files=payload, base=SOURCE, formal=False),
                                 sort_keys=True) + "\n")
    code = (tools / "control249.py").read_text()
    code = rewrite(code, "from control242 import q, context, check, digest, read, save, HERE, WHEEL",
        """import queue202 as q
from queue202 import check,digest,read,save,HERE
import stage160
from deploy183 import WHEEL
from functools import lru_cache


@lru_cache(maxsize=1)
def context(k):
    t = q.score.context(q.D,k)
    t.unified = True
    plan = deploy183.convert(t,stage160.bound(t,q.PLAN))
    check(plan["release"] == WHEEL and stage160.requests(t) == plan["request"]["request_hashes"], "plan")
    return t,plan
""")
    for old, new in [
        ('q.L/"tw246-installb.Q6m65f3b"/"env"', 'HERE/"env"'),
        ("2cb6d1dd3fa0652e8c8c2ca6d5e0e0784f2b82600689cdfe27a9d39f664c8af9", sha(report)),
        ("7d2f9c29a7d243dff937f25ea7bb55d285e844804a78cdbd7c269cec59812efc",sha(venv/"pyvenv.cfg")),
        ("0.2.1", "0.2.0"), ("control249","control338"), ("proof249","proof338"), ("install249","install338"),
        ("qw249-","qw338-"), ("tw249-","tw338-")
    ]:
        code = rewrite(code,old,new)
    (WD / "control338.py").write_text(code)
    proof = (tools / "proof249.py").read_text()
    for old, new in [
        ("5d351b31c632f663191e2a310e1bf58c8124fdfbc5d28e59f473f080b8a51129",
         "fe1542ec2ba07fab212d0b5dde8f250d9cd112f52847e19f8205bb19b4932c42"),
        ("0.2.1","0.2.0"), (r"0\.2\.1",r"0\.2\.0"),
        ('if mode == "verify" or k == 32:', 'if mode == "verify" or k in (32,64):'),
        ('meta["buffers"] == (12 if k == 64 and mode == "measure" else 6)', 'meta["buffers"] == 6')
    ]:
        proof = rewrite(proof,old,new)
    (WD / "proof338.py").write_text(proof)
    with (WD / "launch.sha256").open("x") as f:
        for path in sorted([*WD.glob("*.py"), report, venv/"pyvenv.cfg", *(site/n for n in payload)]):
            print(sha(path), path.relative_to(WD), sep="  ", file=f)
    pin = sha(WD/"launch.sha256")
    print("PIN", pin, flush=True)
    sp.run([sys.executable,"-B","control338.py","check",pin], check=True)


if __name__ == "__main__":
    os.umask(0o077)
    init(Path(sys.argv[1]).resolve(strict=True))
