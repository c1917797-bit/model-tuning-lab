"""Create validation-only metadata, without touching any installed package."""
import argparse
from pathlib import Path
import shutil


def create(dest):
    root=Path(__file__).parent.resolve()
    dest.mkdir(mode=0o700,parents=False,exist_ok=False)
    for x in ("launch_trace","map_trace"):
        shutil.copyfile(root/f"{x}.py",dest/f"{x}.py")
    for folder,module in (("observer","trace_bs"),("probe_site","bound_bs"),("replay_site","gdn_layer_replay")):
        site=dest/folder
        site.mkdir(mode=0o700)
        info=site/f"{module}-1.dist-info"
        info.mkdir(mode=0o700)
        (site/f"{module}.py").write_bytes((root/f"{module}.py").read_bytes().replace(b"\r\n", b"\n"))
        (info/"METADATA").write_text(f"Metadata-Version: 2.1\nName: {module}\nVersion: 1\n", encoding="utf-8")
        (info/"entry_points.txt").write_text(f"[vllm.general_plugins]\n{module} = {module}:register\n", encoding="utf-8")
    print(dest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    create(p.parse_args().dest)
