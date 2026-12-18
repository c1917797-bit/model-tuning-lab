"""Build the online isolation diagnostic from the pinned common long test."""
from pathlib import Path
import sys
from stage_blocks import fixed_sources
from stage_free import materialize


def online_sources(base):
    src = fixed_sources(base)
    launcher = src["hypic_auto_service.py"]
    marker = '    cmd[cmd.index("--enable-chunked-prefill")]="--no-enable-chunked-prefill"'
    if launcher.count(marker) != 1 or launcher.count("launcher=sha(Path(__file__))") != 1:
        raise RuntimeError("unrecognized diagnostic template")
    src["hypic_auto_service.py"] = launcher.replace(marker,
        '    cmd.extend(["--max-num-scheduled-tokens","16384","--scheduler-cls","online_prefill.PrefillFirst"])'
    ).replace("launcher=sha(Path(__file__))",
              'launcher=sha(Path(__file__)),online=sha(base/"online_prefill.py")')
    src["online_prefill.py"] = (base/"online_prefill.py").read_text()
    return src


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    materialize(base, Path(sys.argv[1]), online_sources(base))
