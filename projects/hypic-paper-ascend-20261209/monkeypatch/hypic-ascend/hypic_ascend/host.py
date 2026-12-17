"""Check the installed host and entry point without importing torch or vLLM."""
from importlib.metadata import distribution, entry_points
from importlib.util import find_spec
import os
from pathlib import Path
import sys

from .plugin import adapter_for, source_hash


def inspect_install():
    plugin = distribution("hypic-ascend")
    framework = distribution("vllm")
    device = distribution("vllm-ascend")
    adapter = adapter_for(framework.version, device.version)
    own = Path(__file__).resolve().parent
    if Path(plugin.locate_file("hypic_ascend")).resolve() != own:
        raise RuntimeError("HYPIC imported outside the installed distribution")
    matches = [ep for ep in entry_points(group="vllm.general_plugins") if ep.name == "hypic_ascend"]
    if len(matches) != 1 or matches[0].value != "hypic_ascend.plugin:register":
        raise RuntimeError("missing or duplicate HYPIC general plugin entry")
    if not any(ep.group == "vllm.platform_plugins" and ep.name == "ascend"
               for ep in device.entry_points):
        raise RuntimeError("the upstream Ascend platform entry is missing")
    if "VLLM_PLUGINS" in os.environ:
        allowed = set(os.environ["VLLM_PLUGINS"].split(","))
        if not {"ascend", "hypic_ascend"} <= allowed:
            raise RuntimeError("VLLM_PLUGINS excludes ascend or hypic_ascend")
    paths = {}
    for module in ("vllm", "vllm_ascend"):
        spec = find_spec(module)
        if spec is None or not spec.origin:
            raise RuntimeError(f"install upstream {module} before activating HYPIC")
        path = Path(spec.origin).resolve()
        if own in path.parents:
            raise RuntimeError(f"framework import shadowed by plugin: {module}")
        paths[module] = str(path)
    return dict(python=sys.executable, hypic=plugin.version, host=paths, vllm=framework.version,
                vllm_ascend=device.version, adapter=adapter.VERSION, entry=matches[0].value,
                source_sha256=source_hash())
