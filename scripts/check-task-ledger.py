"""Check the project task ledger without resolving or executing remote jobs."""
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
FILE=".agents/TASKS.md"


def parse(text):
    tasks={}
    for line in text.splitlines():
        if not re.match(r"^\| [A-Z]",line) or line.startswith("| ID |"):
            continue
        row=[s.strip() for s in line.strip("|").split("|")]
        if len(row)!=5 or not all(row) or not re.fullmatch(r"[A-Z][A-Z0-9-]+",row[0]):
            raise ValueError(f"missing ID, status, evidence or next action: {line[:55]}")
        if row[0] in tasks:
            raise ValueError("duplicate task "+row[0])
        tasks[row[0]]=row
    if not tasks:
        raise ValueError("empty task ledger")
    return tasks


def show_goal():
    from datetime import datetime, timezone
    goal=(ROOT/".agents/INFERENCE_GOAL.md").read_text(encoding="utf-8")
    start,end=re.findall(r"(\d{4}-\d\d-\d\d \d\d:\d\d) UTC",goal)
    begin,stop=(datetime.strptime(v,"%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc) for v in (start,end))
    if stop<=begin:
        raise ValueError("invalid goal window")
    now=datetime.now(timezone.utc)
    state="ACTIVE" if begin<=now<stop else ("REVIEW" if now>=stop else "UPCOMING")
    lines=[line for line in goal.splitlines() if line.startswith("| Q")]
    if len(lines)!=2 or {l.split("|")[1].strip() for l in lines}!={"Q32","Q64"}:
        raise ValueError("expected separate Q32 and Q64 goals")
    print(state,start,"to",end,"UTC")
    if state=="REVIEW" and "## 跨周接续" in goal:
        print("CONTINUE follow-up, separate receipts, check device authorization independently")
    for line in lines:
        ident,model,prompt,output,bs,gain,quality=[x.strip() for x in line.strip("|").split("|")]
        if not (model and quality and min(map(int,(prompt,output,bs)))>0 and
                gain=="10%" and quality=="精度无损" and model=="Qwen3.8-27B" and
                (prompt,output,bs)==({"Q32":"32768","Q64":"65536"}[ident],"512","32")):
            raise ValueError("incomplete goal "+ident)
        print(ident,model,prompt,"in",output,"out","BS"+bs,">="+gain,quality)


def check_objective(text):
    """Check current goal text only. Historical receipts have their own targets."""
    text = re.sub(r"\s+", "", text).replace(">=", "≥").replace("％", "%")
    def matches(sentence):
        return (all(term in sentence for term in ("两档", "三轮正式", "吞吐", "精度无损"))
                and re.search(r"中位数各?≥10%", sentence))

    limits = re.findall(r"(?:中位数|增益|提升|目标|门槛|启动线)[各为是≥至少]*(\d+(?:\.\d+)?)%", text)
    if (not any(map(matches, text.split("。"))) or re.search(r"10%(?:只|仅)", text)
            or any(value != "10" for value in limits)):
        raise ValueError("check current objective: Q32 and Q64 each require three formal "
                         "pairs, median whole-model throughput gain >=10% and lossless quality")


def main():
    args = sys.argv[1:]
    if "--objective-stdin" in args:
        args.remove("--objective-stdin")
        check_objective(sys.stdin.buffer.read().decode("utf-8-sig"))
        print("PASS current objective")
    if len(args) > 1:
        raise ValueError("expected at most one base revision")
    show_goal()
    current=(ROOT/FILE).read_text(encoding="utf-8")
    tasks=parse(current)
    check_objective(tasks["TARGET"][4])
    goal = (ROOT/".agents/INFERENCE_GOAL.md").read_text(encoding="utf-8")
    check_objective(goal.split("## 跨周接续", 1)[1].split("\n## ", 1)[0])
    for skill in ("paper-to-ascend", "ascend-inference-tuning-loop"):
        body = (ROOT/".agents/skills"/skill/"SKILL.md").read_text(encoding="utf-8")
        check_objective(next((line for line in body.splitlines() if "两档最终目标" in line), ""))
    for link in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)",current):
        if "://" not in link and not (ROOT/FILE).parent.joinpath(link).is_file():
            raise ValueError("missing local evidence "+link)
    base=args[0] if args else "HEAD"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./~^-]*",base):
        raise ValueError("expected a local Git revision")
    if (ROOT/".git").exists():
        old=subprocess.run(["git","ls-tree",base,"--",FILE],cwd=ROOT,
                           capture_output=True,check=True)
        if old.stdout:
            previous=subprocess.check_output(["git","show",base+":"+FILE],cwd=ROOT).decode()
            missing=parse(previous).keys()-tasks.keys()
            if missing:
                raise ValueError("retain history for "+", ".join(sorted(missing)))
    print("PASS",len(tasks),"tracked tasks")
    for key,(_,title,state,_,_) in tasks.items():
        print(key,state,title)


if __name__=="__main__":
    main()
