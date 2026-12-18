"""Experimental common post-scheduling layout on top of isolated prefill."""
from pathlib import Path
import sys
from stage_online import online_sources
from stage_free import materialize


def layout_sources(base):
    src = online_sources(base)
    launcher = src["hypic_auto_service.py"]
    marker = 'online=sha(base/"online_prefill.py")'
    trace = src["compare_trace.py"]
    init = "    def index(runner,rid):"
    if launcher.count(marker) != 1 or trace.count(init) != 1:
        raise RuntimeError("unexpected template")
    src["hypic_auto_service.py"] = launcher.replace(marker, marker+',layout=sha(base/"row_layout.py")')
    src["row_layout.py"] = (base/"row_layout.py").read_text()
    src["compare_trace.py"] = trace.replace(init, '''    from row_layout import install
    def layout_record(before,after):
        import torch
        log(torch.distributed.get_rank(),"layout",
            before=[digest(x.encode()) for x in before],after=[digest(x.encode()) for x in after])
    install(NPUModelRunner,layout_record)

''' + init)
    return src


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    materialize(base, Path(sys.argv[1]), layout_sources(base))
