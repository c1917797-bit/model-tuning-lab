"""Build the S322 dispatch-boundary variant with the sealed S297 packaging procedure."""
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import build297 as build
import wave322


VERSION = "0.2.2rc5"
STEM = "q38_weave-"+VERSION
WHEEL = STEM+"-py3-none-any.whl"
DIST = STEM+".dist-info"
PAYLOAD = build.NAMES | {DIST+"/"+f for f in ("entry_points.txt","METADATA")}


def configure(folder):
    return patch.multiple(build, HERE=folder, VERSION=VERSION, STEM=STEM,
                          WHEEL=WHEEL, DIST=DIST, PAYLOAD=PAYLOAD)


def make(dest):
    source = (build.PROJECT/"candidates/0.2.2rc4/src/q38_weave/intake.py").read_bytes()
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)
        (folder/"intake297.py").write_bytes(wave322.derive(source))
        with configure(folder):
            build.build(dest)


if __name__ == "__main__":
    make(Path(sys.argv[1]).resolve())
