"""Generate the S137 diagnostic from the pinned S136 readers. No device use."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PINS = {
    "quality136.py": "5fa218ff6bc6481bb9f0ebffbcc11d146c8637c28edad812cbe2e0321c18a959",
    "relay136.sh": "cdebeb942c48021c37efee76612a7436392c5dbeb93eaccb9402e7d615b295cd",
    "score136.py": "4f3ef19190bdb083ed5bf62a560d660f46ec59bb3e4f082a3d8460b74283d56b",
    "grade136.sh": "fbb91c2fa56798813c209b00f12c858e4bb0f85d8953dc42ef2f3c32cae05721",
}


def source(path):
    data = (HERE/path).read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[path]:
        raise ValueError(path)
    return data.decode()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(folder, name, data):
    with (folder/name).open("x") as f:
        f.write(data)


def generate(folder):
    q = source("quality136.py")
    q = q[:q.index("def longest")] + q[q.index("def setup"):]
    q = q[:q.index("    n = t.f.native")] + '''    _, prompts = t.h.inputs()
    s.need(t.h.PINS["prompts"] == "d822f49d6d28fd33dc73e0217e925518044a928a898277006b63a4ea68b3ab99"
           and len(prompts) == 34, "frozen 32K input")
    extra = []
    # Exclude two warmups. Background requests have their own namespace.
    for j, prompt in enumerate(prompts[2:28]):
        s.need(len(prompt) == 32768, "unmodified background")
        body = t.wire.planner.S.request_body({"prompt_token_ids": prompt}, t.h.ALIAS)
        item = dict(task="long-background", ordinal=20000+j, id=f"background-{j:02d}",
                    prompt_sha256=t.wire.C.digest(prompt), prompt_tokens=len(prompt),
                    request_body_sha256=t.wire.C.digest(body), score_frozen_smoke=False)
        extra.append((item, body))
    batch = scored + extra
    w = t.wire
''' + q[q.index("    for i, b in batch:"):]
    write(folder, "quality137.py", q.replace("S136.", "S137.").replace("contextmanager, ExitStack", "contextmanager"))
    r = source("relay136.sh").replace("tw136-q", "tw137-q").replace("relay136", "relay137").replace("quality136", "quality137").replace(
        "tw135-replay.Jobj2CCR/relay135/exit", "tw136-qual.c49QN4Db/relay136/exit")
    if "tw136-qual.c49QN4Db/relay136/exit" not in r:
        raise ValueError("handoff")
    write(folder, "relay137.sh", r)


def graders(stage, folder):
    plan = json.loads((stage/"plan.json").read_bytes())
    if not (stage.name.startswith("tw137-qual.") and plan["prompts"] == 853106
            and plan["rows"] == 32 and plan["score_cases"] == 6 and not plan["formal"]):
        raise ValueError("plan")
    for name in ("smoke57.py", "he57.py", "score57.py", "quality137.py"):
        with (folder/name).open("xb") as f:
            f.write((stage/name).read_bytes())
    a = source("score136.py").replace("quality136", "quality137").replace("tw136-q1", "tw137-q1")
    a = a[:a.index("STAGE = ")] + (
        f'STAGE = "{stage.name}"\nLAUNCH = "{digest(stage / "launch.sha256")}"\nWAVE = "{plan["wave"]}"'
    ) + a[a.index("\n\n\ndef checked"):]
    write(folder, "score137.py", a)
    files = sorted(folder.glob("*.py"))
    if len(files) != 5:
        raise ValueError("scorer inventory")
    write(folder, "launch.sha256", "".join(f"{digest(f)}  {f.name}\n" for f in files))
    g = source("grade136.sh").replace("tw136-qual.c49QN4Db", stage.name).replace(
        "665ce006ce72cd98d09cd614267f08502654d9b5472a4f80e290ae0925029ae1",
        digest(folder/"launch.sha256")).replace("score136.py", "score137.py").replace("relay136/", "relay137/")
    write(folder, "grade137.sh", g)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        generate(Path(sys.argv[1]))
    else:
        graders(Path(sys.argv[1]), Path(sys.argv[2]))
