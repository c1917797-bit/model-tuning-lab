"""Build an isolated verification and timing directory on the original authorized yyp lease."""
from pathlib import Path
import subprocess
import sys
import tempfile


def copy_text(source, target):
    target.write_bytes(source.read_bytes().replace(b"\r\n", b"\n"))


def create(root):
    root = root.resolve(strict=True)
    validation = Path(__file__).resolve().parents[1]
    packet = root.parent
    inputs = packet/"qwen38-c32-frozen-tokens.json"
    tools = packet/"qwen38-v030-c32-admission.a2UKXhD5"
    work = Path(tempfile.mkdtemp(dir=root, prefix="gdn-pairs."))
    print(work, flush=True)
    for name in ("run_arm.py", "run_pairs.py", "design.py"):
        copy_text(validation/"paired_replay"/name, work/name)
    # The original timing launcher had an extra LF at EOF. Recreate its
    # exact bytes so an unchanged rerun binds the same launcher digest.
    launcher = work/"run_arm.py"
    launcher.write_bytes(launcher.read_bytes().rstrip(b"\n")+b"\n\n")
    copy_text(validation/"audit_replay_pairs.py", work/"audit_replay_pairs.py")
    site = work/"site"
    info = site/"gdn_layer_replay-1.dist-info"
    info.mkdir(parents=True)
    source = validation.parents[1]/"gdn-layer-replay-ascend-20261217"/"monkeypatch"/"gdn_layer_replay.py"
    copy_text(source, site/source.name)
    (info/"METADATA").write_text("Metadata-Version: 2.1\nName: gdn-layer-replay\nVersion: 1\n")
    (info/"entry_points.txt").write_text("[vllm.general_plugins]\ngdn_layer_replay = gdn_layer_replay:register\n")
    for filename, program, first, second in (
        ("controlled.json", "audit_decode_replay.py", "hypic-tr51c.VCPwURlo", "hypic-gdn53.WIOZCDbs"),
        ("reconstruction.json", "audit_native_reconstruction.py", "hypic-gdn55.VzOTw8Ib", "hypic-gdn54.qD6bs8gA"),
    ):
        with (work/filename).open("xb") as out:
            subprocess.run([sys.executable, "-B", validation/program, root/first, root/second, inputs, tools],
                           stdout=out, check=True)
    subprocess.run([sys.executable, "-B", work/"design.py"], check=True, stdout=sys.stderr)


if __name__ == "__main__":
    create(Path(sys.argv[1]))
