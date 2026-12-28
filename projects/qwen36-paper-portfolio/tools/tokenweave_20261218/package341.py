"""Export just the validated wheel, matching source, docs and benchmark client.

The package has no prompts, generated responses, model weights, raw tensors,
machine environments, job controllers, Git metadata or other plugin versions.
"""
import base64
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import posixpath
import re
import subprocess as sp
import sys
import zipfile
import verify348
import verify370

from threshold337 import audit, check, ROOT, PACKAGE, WHEEL

SRC = "c4a9f52102facc1d0fc91fe451677f281dfe23d6"
BASE = "projects/qwen36-paper-portfolio"
PLUGIN = BASE + "/plugin/q38_weave"
TOOLS = BASE + "/tools/tokenweave_20261218"
FILENAME = Path(PACKAGE).name
DIST = "q38_weave-0.2.0.dist-info/"
MODULES = {"__init__", "pack38", "tw_capture", "tw_lean", "tw_live", "tw_stream", "vtc22"}


def original(name):
    return sp.check_output(["git", "show", SRC + ":" + PLUGIN + "/" + name], cwd=ROOT)


def extract(raw):
    check(sha256(raw).hexdigest() == WHEEL, "unexpected artifact")
    contents = {}
    with zipfile.ZipFile(BytesIO(raw)) as z:
        records = list(csv.reader(StringIO(z.read(DIST+"RECORD").decode("utf-8"))))
        names = {name for name, _, _ in records}
        check(len(names) == len(records) == len(z.namelist()) and names == set(z.namelist()), "manifest")
        for name, digest, size in records:
            if name == DIST+"RECORD":
                check(not digest and not size, "RECORD")
                continue
            data = z.read(name)
            actual = base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
            check(digest == "sha256="+actual and len(data) == int(size), "wheel member")
            if name.endswith(".py"):
                check(name.startswith("q38_weave/") and name.count("/") == 1 and
                      Path(name).stem in MODULES and data == original("src/"+name), "source mismatch")
                contents["plugin/src/"+name] = data
    check(len(contents) == len(MODULES), "missing module")
    contents["plugin/wheels/"+FILENAME] = raw
    contents["plugin/pyproject.toml"] = original("pyproject.toml")
    return contents


def build(dest):
    head = sp.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
    check(re.fullmatch("[0-9a-f]{40}", head), "commit")
    current = sp.check_output(["git","status","--porcelain"], cwd=ROOT)
    check(not current, "commit and inspect the release before packaging")
    decision = audit()
    check(decision["delivery_pass"], "unqualified")
    files = extract((ROOT/PACKAGE).read_bytes())
    frozen = ROOT / BASE / "releases/q38_weave/0.2.0"
    check(verify370.sources(frozen/"plugin") == 7 and
          all((frozen/name).read_bytes() == data for name, data in files.items()), "frozen sources")
    pages_source = {BASE+"/releases/q38_weave/0.2.0/"+name:name for name in files}
    pages_source[BASE+"/releases/q38_weave/0.2.0/plugin/src/q38_weave"] = "plugin/src/q38_weave"
    files["reports/threshold337.json"] = (json.dumps(decision, indent=2, sort_keys=True,
                                                     allow_nan=False)+"\n").encode()
    pages = {
        PLUGIN+"/INSTALL_020.md": "plugin/INSTALL_020.md",
        BASE+"/reports/Q38_WEAVE_020_RELEASE.md": "reports/Q38_WEAVE_020_RELEASE.md",
        BASE+"/reports/Q38_WEAVE_020_COUNTS.json": "reports/Q38_WEAVE_020_COUNTS.json",
        BASE+"/reports/Q38_WEAVE_020_REGRADE.json": "reports/Q38_WEAVE_020_REGRADE.json",
        TOOLS+"/verify348.py": "tools/verify348.py",
        TOOLS+"/verify370.py": "tools/verify370.py",
        BASE+"/reports/Q38_WEAVE_020_NUMERICS.json": "reports/Q38_WEAVE_020_NUMERICS.json",
        TOOLS+"/PAPER364.md": "reports/native-capacity.md",
        TOOLS+"/PAPER343.md": "reports/installed-native.md",
        TOOLS+"/PAPER350.md": "reports/active-states.md",
        TOOLS+"/PAPER352.md": "reports/mmlu-recheck.md",
        BASE+"/reports/Q38_WEAVE_VALIDATION.md": "reports/Q38_WEAVE_VALIDATION.md",
        BASE+"/tools/q38_weave_bench.py": "tools/q38_weave_bench.py",
        PACKAGE: "plugin/wheels/"+FILENAME,
    }
    for module in ("burst230","split234","bound235","overlap267"):
        name = TOOLS+"/"+module+".py"
        pages[name] = name[len(BASE)+1:]
    for name, target in pages.items():
        if name == PACKAGE:
            continue
        data = sp.check_output(["git", "show", head+":"+name], cwd=ROOT)
        if name.endswith(".md"):
            def resolve(m):
                url = m.group(1)
                if "://" in url or url.startswith("#"):
                    return m[0]
                path, mark, section = url.partition("#")
                path = posixpath.normpath(posixpath.join(posixpath.dirname(name), path))
                if path in pages_source:
                    url = posixpath.relpath(pages_source[path], posixpath.dirname(target))
                elif path in pages:
                    url = posixpath.relpath(pages[path], posixpath.dirname(target))
                else:
                    kind = "tree" if (ROOT/path).is_dir() else "blob"
                    url = "https://github.com/c1917797-bit/model-tuning-lab/"+kind+"/"+head+"/"+path
                return "]("+url+mark+section+")"
            data = re.sub(r"\]\(([^)]+)\)", resolve, data.decode()).encode()
        files[target] = data
    verified = verify348.verify(files["plugin/wheels/"+FILENAME],
                                json.loads(files["reports/Q38_WEAVE_020_COUNTS.json"]), decision)
    check(verified["delivery_pass"], "standalone evidence")
    verify348.regrade_counts(json.loads(files["reports/Q38_WEAVE_020_REGRADE.json"]), decision)
    verify370.observed(json.loads(files["reports/Q38_WEAVE_020_NUMERICS.json"]), decision)
    files["README.md"] = (
        "# q38_weave 0.2.0\n\n"
        "1. 运行原生 vLLM 和 vLLM-Ascend 0.30.0 的环境中，只需安装 plugin/wheels/ 内的一个 wheel。"
        "见[安装和回退](plugin/INSTALL_020.md)。重新构建可在 plugin 下执行 python -m pip wheel --no-deps .，"
        "重新构建的包不保证具有相同的文件哈希。\n"
        "2. [交付报告](reports/Q38_WEAVE_020_RELEASE.md)给出 32K、64K 各三轮正式计时和各任务完整结果。"
        "两档各项相对精度损失均小于 1%，仍有逐题和逐 token 变化。\n"
        "3. [复现说明](reports/Q38_WEAVE_VALIDATION.md)给出原生服务、插件组与独立客户端的参数。"
        "在解压后的根目录执行客户端命令。使用自己的获准输入，勿期待不同分布下得到相同收益。\n\n"
        "4. 执行 `python tools/verify370.py` 校验 7 个源码模块、原 wheel、汇总指标与两档同序数值观察记录。"
        "需要逐项成绩时执行 `python tools/verify348.py`。离线工具不运行模型，不读取原始张量。"
        "仅需 Python 3.9 或以上版本和标准库。首行判分覆盖率约 9.2%，另附未判题的敏感性检查。\n\n"
        "5. 在解压根目录执行 `sha256sum -c SHA256SUMS` 检查全部文件。"
        "源码见 [plugin/src/q38_weave](plugin/src/q38_weave/)。"
        "源代码提交 "+SRC+"。报告提交 "+head+"。\n"
    ).encode()
    files["SHA256SUMS"] = "".join(sha256(v).hexdigest()+"  "+k+"\n" for k,v in sorted(files.items())).encode()
    with zipfile.ZipFile(dest, "x") as z:
        for name,data in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(name, (2026,12,28,0,0,0)), data, zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(dest) as z:
        check(z.testzip() is None and set(z.namelist()) == set(files)
              and all(z.read(k) == v for k,v in files.items()), "bad archive")
    print(json.dumps(dict(path=str(dest), files=len(files), wheel=WHEEL, report_commit=head,
                          sha256=sha256(dest.read_bytes()).hexdigest()), sort_keys=True))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
