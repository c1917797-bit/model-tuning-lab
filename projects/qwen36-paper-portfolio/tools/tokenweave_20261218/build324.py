"""Build the S324 short-frame guard variant with the sealed S297 packaging procedure."""
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import build297 as build
import wave324


VERSION = "0.2.2rc6"
STEM = "q38_weave-"+VERSION
WHEEL = STEM+"-py3-none-any.whl"
DIST = STEM+".dist-info"
PAYLOAD = build.NAMES | {DIST+"/"+f for f in ("entry_points.txt","METADATA")}


_sources = build.sources


def sources(project, extra):
    return wave324.gate(_sources(project,extra))


def configure(folder):
    return patch.multiple(build, HERE=folder, VERSION=VERSION, STEM=STEM,
                          WHEEL=WHEEL, DIST=DIST, PAYLOAD=PAYLOAD, sources=sources)


def make(dest):
    source = (build.PROJECT/"candidates/0.2.2rc4/src/q38_weave/intake.py").read_bytes()
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)
        (folder/"intake297.py").write_bytes(wave324.derive(source))
        with configure(folder):
            build.build(dest)


if __name__ == "__main__":
    make(Path(sys.argv[1]).resolve())
