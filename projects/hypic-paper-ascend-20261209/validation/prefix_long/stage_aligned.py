"""Create the aligned follow-up outside the model package. Source files stay immutable."""
from pathlib import Path
import sys


def sources(base):
    client=(base/"compare_long.py").read_text()
    service=(base/"hypic_auto_service.py").read_text()
    client=client.replace('if phase=="full":','if phase=="ref":').replace('("full","cold","hot")','("cold","hot")')
    marker='    (folder/"complete").touch(exist_ok=False)'
    extra='''    if arm=="B":
        for row in rows:
            if row["index"]!=30:
                send(row,"ref")
                send(row,"pair")
'''
    client=client.replace(marker,extra+marker)
    service=service.replace('"--enable-hypic"','"--enable-hypic-aligned"').replace(
        '    if args.arm=="A":\n        cmd.extend(["--long-prefill-token-threshold"',
        '    cmd.extend(["--long-prefill-token-threshold"')
    if not ('send(row,"pair")' in client and '"full"' not in client and '--enable-hypic-aligned' in service
            and 'if args.arm=="A"' not in service):
        raise RuntimeError("unexpected template")
    return {"compare_long.py":client, "hypic_auto_service.py":service,
            "compare_trace.py":(base/"compare_trace.py").read_text()}


def register(dst):
    info=dst/"hypic_compare-0.1.dist-info"
    info.mkdir()
    (info/"METADATA").write_text("Metadata-Version: 2.1\nName: hypic-compare\nVersion: 0.1\n")
    (info/"entry_points.txt").write_text("[vllm.general_plugins]\nhypic_compare = compare_trace:register\n")


if __name__=="__main__":
    root=Path(__file__).resolve().parent
    dest=Path(sys.argv[1])
    if dest.resolve()!=root:
        dest.mkdir()
        for name,src in sources(root).items():
            compile(src,name,"exec")
            with (dest/name).open("x",newline="\n") as out:
                out.write(src)
    register(dest)
