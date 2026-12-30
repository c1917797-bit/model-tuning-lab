"""Check the project task ledger without resolving or executing remote jobs."""
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
FILE=".agents/TASKS.md"
PROFILES = {"Q32": ("32768", "10%"), "Q64": ("65536", "15%")}
QUALITY = "LongBenchv2全量503题与达长子集的精度相对损失均<1%"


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
                re.sub(r"\s+", "", quality)==QUALITY):
            raise ValueError("incomplete goal "+ident)
        print(ident,model,prompt,"in",output,"out","BS"+bs,">="+gain,quality)


def check_objective(text):
    """Check current goal text only. Historical receipts have their own targets."""
    text = re.sub(r"\s+", "", text).replace("％", "%").replace("＜", "<").replace("＞", ">")
    text = text.replace(">=", "≥").replace("<=", "≤").replace("严格小于", "<")
    text = text.replace("−", "-").replace("×", "*").replace("（", "(").replace("）", ")")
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
        rf"64K(?:≥|至少|不低于){PROFILES['Q64'][1]}",
        r"(?:各|每)档LongBenchv2全量503题(?:与|和)(?:达到目标长度的|达长)子集分别比较答对数",
        r"A为原生答对数[，,]B为插件答对数",
        r"两组均要求A>0[，,]精度相对损失\(A-B\)/A<1%[，,]按整数100\*\(A-B\)<A判定",
    )
    conflict = (
        r"(?<!\d)(?:11|30)%|(?:精度|准确率)(?:相对)?损失(?:门槛|上限)?(?:为|是)?(?:[<≤]|不超过|小于)\d"
        r"|(?:达到|提升|≥)10%(?:即|可|即可|就能)?(?:提前)?启动精度"
        r"|(?:精度|准确率|答对数)(?:均|须|必须)?(?:不下?降|无损)|B(?:答对数)?≥(?:0\.99)?A"
        r"|(?:精度相对损失\(A-B\)/A|100\*\(A-B\))≤|(?:损失|容差)≤?1个?百分点"
        r"|(?:中位数|增益|提升|目标|门槛|启动线)(?:各|均|为|是|≥|至少|不低于)*\d+(?:\.\d+)?%"
        rf"|32K(?:≥|至少|不低于)(?!{PROFILES['Q32'][1]})\d+(?:\.\d+)?%"
        rf"|64K(?:≥|至少|不低于)(?!{PROFILES['Q64'][1]})\d+(?:\.\d+)?%"
        r"|(?:采用|使用|改为|原生|开启|启用|基线|[+＋])MTP1(?!\d)"
        r"|(?:要求|必须|仍需|验收|门槛|目标)逐题零回退|逐题零回退(?:作为|为|是)(?:最终)?(?:验收|门槛)"
    )
    # A separate strict score is informative. It must not replace the loss limit.
    rules = active.replace("同时报告B≥A是否成立", "")
    if (not all(term.lower() in active.lower() for term in terms)
            or not all(re.search(pattern, active, re.I) for pattern in required)
            or re.search(conflict, rules, re.I)):
        raise ValueError("check current objective: Qwen3.8-27B BF16 TP4 PC+MTP3, B-only plugin, "
                         "512 output BS32, median output throughput gain >=10% at 32K and >=15% at 64K in "
                         "three formal pairs each, LongBench v2 A>0 and 100*(A-B)<A on all 503 and long subset")


def check_delivery(text):
    """Keep the reporting goal distinct from the numerical acceptance rule."""
    normalized = re.sub(r"\s+", "", text)
    required = ("同时报告B≥A是否成立", "争取逐题零回退", "两档共用一个独立monkeypatchwheel",
                "全部通过后交付一份含两组完整命令的HTML报告")
    if not all(term in normalized for term in required):
        raise ValueError("check strict score reporting, common wheel and final HTML reproduction instructions")


def check_document(text):
    check_objective(text)
    check_delivery(text)


def check_quality_protocol(goal):
    """Keep the scoring rule separate from the format518 data-quality check."""
    protocol = goal.partition("## 共同协议")[2].split("\n## ", 1)[0]
    normalized = re.sub(r"\s+", "", protocol).replace("−", "-")
    required = ("32K须达到0.10，64K须达到0.15", "首对完整计时的吞吐提升达到15%",
                "正式精度只用公开原版`0shot.txt`", "不得追加提示、改题", "原答案提取规则", "128个token上限", "原生答对数A", "插件答对数B",
                "100*(B-A)/N", "A>0", "100*(A-B)<A", "恰好1%不通过",
                "本轮内部数据质量检查要求完整可判率≥99%", "原生A/A波动", "归因未定",
                "原数值与状态门槛保持不变", "确认插件引入差异后只修复插件B", "保留原生A和原始评测协议")
    missing = [term for term in required if term not in normalized]
    if missing:
        raise ValueError("check quality protocol: " + ", ".join(missing))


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
    check_document(tasks["TARGET"][4])
    goal = (ROOT/".agents/INFERENCE_GOAL.md").read_text(encoding="utf-8")
    check_document(goal.split("## 跨周接续", 1)[1].split("\n## ", 1)[0])
    check_quality_protocol(goal)
    handoff = (ROOT/".agents/HANDOFF.md").read_text(encoding="utf-8")
    for doc in (current, handoff):
        check_document(doc.split("\n## ", 1)[0])
    for skill in ("paper-to-ascend", "ascend-inference-tuning-loop", "ascend-benchmark-evidence"):
        body = (ROOT/".agents/skills"/skill/"SKILL.md").read_text(encoding="utf-8")
        check_document(next((line for line in body.splitlines() if "两档最终目标" in line), ""))
    readme = (ROOT/"projects/qwen36-paper-portfolio/README.md").read_text(encoding="utf-8")
    scope = readme.partition("## 这一轮要证明什么")[2].split("\n## ", 1)[0]
    check_delivery(scope)
    if f"32K ≥{PROFILES['Q32'][1]}、64K ≥{PROFILES['Q64'][1]}" not in scope or "100*(A−B) < A" not in scope:
        raise ValueError("portfolio README has stale performance or quality thresholds")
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
    # Match the UTF-8 objective input when Windows redirects the Chinese ledger.
    if sys.platform == "win32" and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    main()
