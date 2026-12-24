"""Read bounded evidence as data. Each observation refers to a line in one source."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
import unicodedata


def digest(text):
    return hashlib.sha256(text.replace("\r\n", "\n").encode()).hexdigest()


@dataclass(frozen=True)
class Pair:
    name: str
    unit: str
    goal: str
    before: float
    after: float
    line: int
    count: int = 0


# Only these exact aliases have an intrinsic objective. Other metrics need intent.
KNOWN = {"weighted tpot": ("tpot", "min"), "tpot": ("tpot", "min"),
         "ttft p95": ("ttft p95", "min"), "tpot p95": ("tpot p95", "min"),
         "batch duration": ("batch duration", "min"),
         "output throughput": ("throughput", "max"), "throughput": ("throughput", "max")}
INTENT = {"higher is better": "max", "lower is better": "min",
          "越高越好": "max", "越低越好": "min", "越大越好": "max", "越小越好": "min",
          "minimize": "min", "maximize": "max"}
NUMBER = r"(\d{1,12}(?:\.\d{1,12})?)"
UNIT = r"([a-zA-Zµ%\u4e00-\u9fff][\w/%².-]{0,20})?"
CHANGE = re.compile(
    r"([^;；。!?|=<>\x60]{1,88}?)\s*(?:(fell|rose|changed|improved|regressed) )?(?:from |从|由|[=:])?\s*"
    + NUMBER + r"\s*" + UNIT.replace("{0,20}", "{0,20}?") + r"\s*(?:→|->|=>| to |降至|升至|变为|到|至)\s*"
    + NUMBER + r"\s*" + UNIT, re.I)
UNSAFE = re.compile(r"\b(?:not|never|expected|example|should|would|target|if|may|forecast|invalid)\b|"
                    r"示例|假设|预计|没有|未能|计划|目标|无效|不曾|若|可能", re.I)


def metric(raw, left, right, u1, u2, line, verb=""):
    name = " ".join(raw.casefold().split())
    intents = [v for k, v in INTENT.items() if k in name]
    for k in INTENT:
        name = name.replace(k, "")
    name = re.sub(r"\bmedian\b|\(\s*\)", "", name).strip(" :,")
    suffix = re.search(r"\(([^()]+)\)$", name)
    unit = ""
    if suffix:
        unit = raw[raw.rfind("(")+1:raw.rfind(")")].strip()
        name = name[:suffix.start()].strip()
    if not re.fullmatch(r"[\w][\w .-]{0,63}", name) or name.endswith(("-", ".")) or UNSAFE.search(name):
        raise ValueError("ambiguous metric")
    if name in KNOWN:
        name, preferred = KNOWN[name]
        intents.append(preferred)

    def normalize(x, u):
        if not re.fullmatch(NUMBER, x.strip()) or u and not re.fullmatch(UNIT, u):
            raise ValueError("unsupported value")
        prefix, sep, denominator = u.partition("/")
        factor = {"ms": .001, "us": .000001, "µs": .000001}.get(prefix)
        return (float(x) * factor, "s" + sep + denominator) if factor else (float(x), u or "1")

    a, ua = normalize(left, u1 or unit or u2 or "")
    b, ub = normalize(right, u2 or unit or u1 or "")
    if ua != ub or unit and normalize("1", unit)[1] != ua:
        raise ValueError("incompatible units")
    if not all(map(math.isfinite, (a, b))) or ua == "%" and max(a, b) > 100:
        raise ValueError("out of range")
    if verb == "fell" and b >= a or verb == "rose" and b <= a:
        raise ValueError("contradictory observation")
    if verb in ("improved", "regressed"):
        if a == b:
            raise ValueError("contradictory outcome")
        intents.append("max" if (verb == "improved") == (b > a) else "min")
    if len(set(intents)) > 1:
        raise ValueError("conflicting objective")
    return Pair(name, ua, intents[0] if intents else "unknown", a, b, line)


def counted(name, left, right, number):
    if not all(re.fullmatch(r"\d{1,10}/\d{1,10}", v) for v in (left, right)):
        raise ValueError("bad count")
    a, n = map(int, left.split("/"))
    b, m = map(int, right.split("/"))
    if n != m or not n or max(a, b) > n or not re.fullmatch(r"[\w .-]{1,48}", name):
        raise ValueError("incomparable counts")
    return Pair(name.casefold() + " accuracy", "fraction", "max", a/n, b/n, number, n)


def extract(text):
    if len(text.encode()) > 1_048_576 or "\0" in text:
        raise ValueError("invalid report")
    pairs, issues = [], []
    table, fence = None, None
    for number, line in enumerate(text.splitlines(), 1):
        if len(line) > 4096:
            raise ValueError("line limit")
        line = unicodedata.normalize("NFKC", line.strip())
        if line.startswith(("\x60\x60\x60", "~~~")):
            if fence is None:
                fence = line[:3]
            elif fence == line[:3]:
                fence = None
            table = None
            continue
        if fence or not line or line.startswith(("#", ">", "<")):
            table = None
            continue
        if line.startswith("|"):
            cols = [c.strip() for c in line.strip("|").split("|")]
            header = [c.casefold() for c in cols]
            if header[0] in ("metric", "指标", "数据集", "gsm8k 场景"):
                table = None
                for a, b, mode in (("g1 median", "g2 median", "metric"),
                                   ("baseline", "candidate", "metric"), ("基线", "候选", "metric"),
                                   ("g1正确/总数", "g2正确/总数", "counts"),
                                   ("原生答对", "插件答对", "counts")):
                    if header.count(a) == header.count(b) == 1:
                        table = header.index(a), header.index(b), mode, len(header)
                        break
                continue
            if table and not re.fullmatch("[-: ]+", cols[0]):
                i, j, mode, size = table
                try:
                    if len(cols) != size:
                        raise ValueError("ragged table")
                    if mode == "counts":
                        pairs.append(counted(cols[0], cols[i], cols[j], number))
                    else:
                        pairs.append(metric(cols[0], cols[i], cols[j], "", "", number))
                except ValueError as exc:
                    issues.append([number, str(exc)])
            continue
        table = None
        answer = re.fullmatch(r"Frozen (\w+) scorer extracted ([A-Z]); reference ([A-Z])\. "
                              r"Semantic correctness (failed|passed)\.?", line)
        if answer:
            dataset, actual, expected, verdict = answer.groups()
            if (actual == expected) == (verdict == "passed"):
                pairs.append(Pair(dataset.lower()+" semantic", "match", "max", 1,
                                  int(actual == expected), number))
            else:
                issues.append([number, "conflicting answer"])
            continue
        for clause in re.split(r"(?<=\.)\s+|[;；。]", line):
            clause = re.sub(r"\s+\(\d[^()]*\)\.?$", "", clause.strip()).rstrip(". ")
            if len(clause) > 180 or not re.search(r"\d.*(?:→|->|=>| to |降至|升至|变为|到|至)\s*\d", clause):
                continue
            match = CHANGE.fullmatch(clause)
            if not match:
                issues.append([number, "unparsed change"])
                continue
            name, verb, left, ua, right, ub = match.groups()
            try:
                if UNSAFE.search(clause):
                    raise ValueError("non-observation")
                pairs.append(metric(name, left, right, ua, ub, number, (verb or "").lower()))
            except ValueError as exc:
                issues.append([number, str(exc)])
    if len(pairs) > 64 or fence:
        raise ValueError("report exceeds limits or contains open fence")
    return pairs, issues
