"""Build the opt-in 0.3.0 wheel from the standalone source. No edits to 0.2.0."""
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile
from unittest.mock import patch

import build297 as common

RELEASES = Path(__file__).resolve().parents[2] / "releases/q38_weave"
SOURCE = RELEASES / "0.3.0/plugin"
PARENT = RELEASES / "0.2.0/plugin"
VERSION = "0.3.0"
STEM = "q38_weave-" + VERSION
FILE = STEM + "-py3-none-any.whl"
DIST = STEM + ".dist-info"
FILES = {"q38_weave/" + f + ".py" for f in common.MODULES | {"device"}}
PAYLOAD = FILES | {DIST + "/" + f for f in ("entry_points.txt", "METADATA")}
OLD = "044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f"


def check_sources():
    common.need(common.digest((PARENT/"wheels/q38_weave-0.2.0-py3-none-any.whl").read_bytes()) == OLD,
                "unexpected base release")
    raw = {p.relative_to(SOURCE/"src").as_posix():p.read_bytes() for p in (SOURCE/"src").rglob("*.py")}
    common.need(set(raw)==FILES and all(b"\r" not in v for v in raw.values()), "sources")
    for p in ("tw_stream.py", "tw_lean.py"):
        common.need((PARENT/"src/q38_weave"/p).read_bytes() == raw["q38_weave/"+p], "compute drift")
    for p in ("pack38.py", "vtc22.py"):
        pin = sha256(raw["q38_weave/"+p]).hexdigest().encode()
        common.need(raw["q38_weave/tw_live.py"].count(pin) == 1, "stale internal fingerprint "+p)
    return raw


def build(dest):
    raw = check_sources()
    dest = dest.resolve()
    dest.mkdir(exist_ok=True, parents=True)
    file = dest/FILE
    common.need(not file.exists(), "choose a fresh output directory")
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)/"plugin"
        for path, data in raw.items():
            f = project/"src"/path
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_bytes(data)
        shutil.copyfile(SOURCE/"pyproject.toml", project/"pyproject.toml")
        sp.run([sys.executable,"-B","-m","pip","wheel","--no-deps","--no-index","--no-build-isolation",
                "--disable-pip-version-check","--no-cache-dir","--wheel-dir",tmp,"."],
               cwd=project,env=dict(os.environ,SOURCE_DATE_EPOCH="1798416000",PYTHONHASHSEED="0"),check=True)
        wheel = Path(tmp)/FILE
        pin = common.digest(wheel.read_bytes())
        with patch.multiple(common, VERSION=VERSION,STEM=STEM,WHEEL=FILE,DIST=DIST,
                            NAMES=FILES,PAYLOAD=PAYLOAD):
            hashes = common.verify(wheel,raw,pin)
            site = Path(tmp)/"site"
            sp.run([sys.executable,"-B","-m","pip","install","--no-index","--no-deps","--no-compile",
                    "--disable-pip-version-check","--target",str(site),str(wheel)],check=True)
            common.site_check(site,hashes)
        with file.open("xb") as out:
            out.write(wheel.read_bytes())
    print(pin+"  "+FILE)


if __name__=="__main__":
    build(Path(sys.argv[1]))
