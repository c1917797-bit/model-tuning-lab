"""Check the project task ledger without resolving or executing remote jobs."""
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
FILE=".agents/TASKS.md"
PROFILES = {"Q32": ("32768", "11%"), "Q64": ("65536", "15%")}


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
    if len(lines)!=len(PROFILES) or {l.split("|")[1].strip() for l in lines}!=set(PROFILES):
        raise ValueError("expected separate Q32 and Q64 goals")
    print(state,start,"to",end,"UTC (original window only)")
    if state=="REVIEW" and "## 跨周接续" in goal:
        print("CONTINUE follow-up, separate receipts, check device authorization independently")
    print("Current protocol: BF16, vLLM/vLLM-Ascend 0.30.0 TP4, native PC+MTP3, B-only plugin, median of three formal pairs")
    for line in lines:
        ident,model,prompt,output,bs,gain,quality=[x.strip() for x in line.strip("|").split("|")]
        if not (model=="Qwen3.8-27B" and (prompt,gain)==PROFILES[ident] and
                (output,bs)==("512","32") and
                re.sub(r"\s+", "", quality)=="LongBenchv2全量503题与达长子集答对数均不下降"):
            raise ValueError("incomplete goal "+ident)
        print(ident,model,prompt,"in",output,"out","BS"+bs,">="+gain,quality)


def check_objective(text):
    """Check current goal text only. Historical receipts have their own targets."""
    text = re.sub(r"\s+", "", text).replace("％", "%").replace("＜", "<").replace("＞", ">")
    text = text.replace(">=", "≥").replace("<=", "≤").replace("严格小于", "<")
    # Match the active protocol only. Previous runs may be mentioned as history.
    active = "".join(s + "。" for s in re.split(r"[。\n]", text)
                     if not re.match(r"(?:历史|旧版|MTP1旧成绩|MTP1历史)", s))
    terms = ("Qwen3.8-27B", "BF16", "vLLM-Ascend", "0.30.0", "原生", "独立", "同时放行",
             "两档", "三轮正式", "配对", "整模", "输出吞吐", "LongBenchv2", "全量", "答对数")
    required = (
        r"vLLM(?!-Ascend)", r"(?<!M)TP4(?!\d)", r"MTP3(?!\d)", r"(?:A?PC|前缀缓存)",
        r"(?:仅|只有|只在)B(?:组|臂)?(?:额外|独立|单独)?(?:加载|启用|加|开启)", r"(?:插件|monkeypatch)",
        r"(?<!\d)32K[、,，/和]64K输入", r"(?:固定输出|输出固定)512(?![\dK])", r"BS32(?!\d)",
        rf"中位数(?:要求|为)?32K(?:≥|至少|不低于){PROFILES['Q32'][1]}[、,，/和]"
        rf"64K(?:≥|至少|不低于){PROFILES['Q64'][1]}", r"精度(?:不降|不下降|无损)",
        r"(?<!\d)503(?!\d)", r"(?:达到.{0,8}长度|达长|满长|达到档位|达到目标|达标).{0,6}子集",
        r"(?:各|每)档", r"(?<!平)(?:均|分别|各)(?:要求|须|需)?(?:B≥A|(?:答对数)?(?:不降|不下降|不低于原生))",
    )
    conflict = (
        r"(?<!\d)(?:10|30)%|(?:精度|准确率)(?:相对)?损失(?:门槛|上限)?(?:为|是)?(?:[<≤]|不超过|小于)\d"
        r"|(?:中位数|增益|提升|目标|门槛|启动线)(?:各|均|为|是|≥|至少|不低于)*\d+(?:\.\d+)?%"
        rf"|32K(?:≥|至少|不低于)(?!{PROFILES['Q32'][1]})\d+(?:\.\d+)?%"
        rf"|64K(?:≥|至少|不低于)(?!{PROFILES['Q64'][1]})\d+(?:\.\d+)?%"
        r"|(?:采用|使用|改为|原生|开启|启用|基线|[+＋])MTP1(?!\d)"
        r"|(?:要求|必须|仍需|验收|门槛|目标)逐题零回退|逐题零回退(?:作为|为|是)(?:最终)?(?:验收|门槛)"
    )
    if (not all(term.lower() in active.lower() for term in terms)
            or not all(re.search(pattern, active, re.I) for pattern in required)
            or re.search(conflict, active, re.I)):
        raise ValueError("check current objective: Qwen3.8-27B BF16 TP4 PC+MTP3, B-only plugin, "
                         "512 output BS32, median output throughput gain >=11% at 32K and >=15% at 64K in "
                         "three formal pairs each, LongBench v2 B>=A on all 503 and long subset")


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
    handoff = (ROOT/".agents/HANDOFF.md").read_text(encoding="utf-8")
    for doc in (current, handoff):
        check_objective(doc.split("\n## ", 1)[0])
    for skill in ("paper-to-ascend", "ascend-inference-tuning-loop", "ascend-benchmark-evidence"):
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
