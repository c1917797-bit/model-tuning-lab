"""Print a private, read-only review of three local Git snapshots. No network or execution."""
import argparse
from collections import Counter
import datetime as dt
from decimal import Decimal
from pathlib import Path
import re
import subprocess
from urllib.parse import quote, urlsplit

import yaml


ROOT = Path(__file__).resolve().parents[1]
VAULT = "c1917797-bit/obsidian"
WORKSPACE = "MozhiJiawei/Mozhi-s-AgentWorkspace"
RADAR = "3_AI情报日历/Inbox/InferenceRadar/"
POOL = "4_AI情报洞察/技术洞察/推理压缩/昇腾推理优化候选池.md"
RULES = "1_AI情报溯源/规则/AI推理情报评分与核验规则.md"
WEIGHTS = {"evidence":30, "impact":25, "novelty":20, "relevance":15, "urgency":10}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), "--no-pager", *args],
                                   timeout=60).decode("utf-8-sig").rstrip("\r\n")


def head(repo, slug):
    remote = git(repo, "remote", "get-url", "origin").removesuffix(".git")
    if remote not in ("https://github.com/"+slug, "git@github.com:"+slug):
        raise ValueError("unexpected upstream for "+slug)
    return git(repo, "rev-parse", "--verify", "refs/remotes/origin/main^{commit}")


def blob(slug, rev, path=""):
    suffix = "blob/"+rev+"/"+quote(path) if path else "commit/"+rev
    return "https://github.com/"+slug+"/"+suffix


def classify(text, day):
    parts = text.lstrip("\ufeff").replace("\r\n","\n").split("\n---\n", 1)
    if len(parts) != 2 or not parts[0].startswith("---\n"):
        raise ValueError("missing frontmatter")
    info = yaml.safe_load(parts[0][4:])
    if not isinstance(info,dict) or info.get("type") != "inference-signal":
        raise ValueError("not a signal")
    scores = [info[k+"_score"] for k in (*WEIGHTS,"overall")]
    if not all(type(v) in (float,int) and 0 <= v <= 5 for v in scores):
        raise ValueError("invalid score")
    expected = sum(Decimal(str(v))*w for v,w in zip(scores, WEIGHTS.values())) / 100
    age = (day-dt.date.fromisoformat(str(info["discovered"])[:10])).days
    url = urlsplit(str(info.get("primary_source","")))
    valid = url.scheme == "https" and url.hostname and not url.username and url.path.strip("/")
    # Rounding to one decimal can account for a difference of up to 0.05.
    drift = abs(expected-Decimal(str(scores[-1]))) > Decimal("0.05")
    candidate = info.get("status") == "candidate" and info.get("decision") == "verify"
    if not valid or scores[0] < 2:
        reason = "证据不足"
    elif not candidate:
        reason = "非待核验"
    elif not 0 <= age < 7:
        reason = "窗口外"
    elif drift:
        reason = "需复核分数"
    elif expected < Decimal("3.2"):
        reason = "待观察"
    else:
        reason = "待核验"
    return reason, expected, drift, (url.hostname, url.path.rstrip("/"), url.query)


def radar(vault, rev, day):
    paths = git(vault, "ls-tree", "-r", "--name-only", "-z", rev, "--", RADAR)
    counts, shortlist, seen = Counter(), [], set()
    for path in sorted(paths.split("\0"), reverse=True):
        if not re.fullmatch(re.escape(RADAR)+r"\d{4}-\d{2}/[^/]+\.md", path):
            continue
        counts["总数"] += 1
        try:
            reason, score, drift, source = classify(git(vault,"show",rev+":"+path),day)
        except (ValueError, KeyError, TypeError, yaml.YAMLError):
            counts["格式异常"] += 1
            continue
        counts["分差"] += int(drift)
        if reason == "待核验":
            if source in seen:
                reason = "来源重复"
            else:
                seen.add(source)
                shortlist.append((score, path))
        counts[reason] += 1
    return counts, sorted(shortlist,reverse=True)[:5]


def weekly(vault, workspace, day):
    v, w = head(vault,VAULT), head(workspace,WORKSPACE)
    counts, rows = radar(vault,v,day)
    start = day-dt.timedelta(days=6)
    out = ["---", "title: 推理洞察与维护者周审", f"date: {day}", "status: draft",
           "tags: [推理优化, 维护者, 周审]", "---", "", f"# {start} 至 {day} 的维护者周审", "",
           "## 来源事实", "",
           f"- [洞察库快照]({blob(VAULT,v)}) · [候选池]({blob(VAULT,v,POOL)}) · "
           f"[评分规则]({blob(VAULT,v,RULES)})",
           f"- [Mozhi 快照]({blob(WORKSPACE,w)}) · [提交前检查]("
           f"{blob(WORKSPACE,w,'docs/operations/pre-commit-gates.md')})",
           f"- 维护者本地提交 `{git(ROOT,'rev-parse','HEAD')[:12]}`。以下只读已提交快照。",
           "", "### 情报筛选", "",
           f"共 {counts['总数']} 张月目录卡，窗口外 {counts['窗口外']} 张，"
           f"本周符合初筛 {counts['待核验']} 张。按分数展示至多 5 张，每个来源只保留一张。",
           f"格式异常 {counts['格式异常']} 张，证据不足 {counts['证据不足']} 张，"
           f"全库与公式差值大于 0.05 的有 {counts['分差']} 张。保留原分数，不自动晋升。"]
    for i,(score,path) in enumerate(rows,1):
        out.append(f"- [候选 {i}]({blob(VAULT,v,path)}) · 复算 {score} · 先核对实现、许可、瓶颈和反例")
    if not rows:
        out.append("本周没有通过初筛的新卡。旧候选保留原模型范围。")
    out += ["", "### Mozhi 工作流变更", ""]
    history = git(workspace, "log", "-12", "--format=%H %cs", w)
    found = 0
    for line in history.splitlines():
        commit, date = line.split()
        if not start <= dt.date.fromisoformat(date) <= day:
            continue
        if not git(workspace, "rev-list","--parents","-1",commit).startswith(commit+" "):
            continue  # never interpret a shallow boundary as a repository-wide update
        files = git(workspace, "diff","--name-only",commit+"^",commit,"--").splitlines()
        labels = [tag for prefix,tag in (("skills/","技能版本"),("docs/skill-dependencies","依赖复核"),
                  ("docs/skill-docs","文档复核"),("loops/","工作流"),("scripts/","脚本"),
                  ("AGENTS.md","注册表")) if any(f.startswith(prefix) for f in files)]
        if labels:
            out.append(f"- [{date} · {commit[:8]}]({blob(WORKSPACE,commit)}) · "+"、".join(labels))
            found += 1
        if found == 3:
            break
    if not found:
        out.append("最近 12 个提交中未找到本周可比较的相关改动。")
    out += ["", "### 本地切换实验", ""]
    records = git(ROOT,"ls-tree","-r","--name-only","HEAD","--",".agents/experiments/").splitlines()
    for file in sorted(records,reverse=True):
        m = re.fullmatch(r".agents/experiments/exp-(\d{8})-switch-[a-z0-9-]+\.yaml",file)
        if m and start <= dt.datetime.strptime(m[1],"%Y%m%d").date() <= day:
            item = yaml.safe_load(git(ROOT,"show","HEAD:"+file))
            labels = {"rejected":"已否决","accepted":"仅限原范围通过","inconclusive":"待复核"}
            out.append(f"- [{Path(file).stem}]({(ROOT/file).as_uri()}) · "
                       +labels.get(item["decision"],"需检查"))
    out += ["", "## Codex 分析", "", "先比对技能、实现、依赖和评测协议的变化。"
            "程序只抽取变化位置，是否值得借鉴要看提交差异与现有测试。", "",
            "## 关联笔记", "", "[[昇腾推理优化候选池]] · [[昇腾调优经验_model-tuning-lab]]", "",
            "## 待验证问题", "", "哪一条线索能命中当前模型已测瓶颈？先核对配置、参考输出、反例和回退。"
            "证据不足时只列问题。周审本身不申请设备或修改 Skill。"]
    return "\n".join(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--vault",type=Path,required=True)
    cli.add_argument("--workspace",type=Path,required=True)
    cli.add_argument("--as-of",type=dt.date.fromisoformat,default=dt.date.today())
    args = cli.parse_args()
    print(weekly(args.vault,args.workspace,args.as_of))
