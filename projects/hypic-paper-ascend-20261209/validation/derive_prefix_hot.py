"""Build the dev2 hot-only launcher beside the frozen dev1 protocol, without changing it."""
from pathlib import Path
import hashlib

SOURCE = "73060aea48c12a26b8af4018a056e15d1671e30363c2d72cc5934c4002f3860c"
DEV1 = "3894576ae6f98817e9941fe45f95acfa70d7233dbd528afe19248154d137ce88"
DEV2 = "a8e82ff6a967ed8227c79985565a99bd9f9083a94344239775c4098547adb59d"


def derive(base):
    src = (base/"prefix_quality_service.py").read_text(encoding="utf-8").replace("\r\n","\n")
    if hashlib.sha256(src.encode()).hexdigest()!=SOURCE:
        raise ValueError("unexpected dev1 launcher")
    start = src.index("        subprocess.run([sys.executable,")
    stop = src.index("        for phase in",start)
    hot = src[:start] + src[stop:]
    return (hot.replace(DEV1, DEV2).replace("dev1 wheel","dev2 wheel")
            .replace('("natural", "challenge")','("pre-challenge", "challenge")')
            .replace('choices=("A", "B")','choices=("B",)'))


if __name__=="__main__":
    base = Path(__file__).resolve().parent
    derived = derive(base)
    guard = (base/"run_qa.sh").read_text().replace("prefix_quality_service.py","prefix_hot_only.py")
    with (base/"prefix_hot_only.py").open("xb") as f:
        f.write(derived.encode())
    with (base/"run_hot_only.sh").open("xb") as f:
        f.write(guard.encode())
