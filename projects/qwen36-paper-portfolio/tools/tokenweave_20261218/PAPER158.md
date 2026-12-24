# 64K 部署 HumanEval 全量通过无退化检查

[目标](../../../../.agents/INFERENCE_GOAL.md) · [本次回执](../../../../.agents/experiments/exp-20261224-tokenweave-q64-humaneval-complete.yaml) · [插件启用方法](PAPER150.md) · [吞吐和时延复核](PAPER157.md)

截至 2026-12-24 00:16 UTC。64K 部署的 HumanEval 和 GSM8K 全量均未出现原对变错。32K 部署已配对 768 道 GSM8K。原生组与插件组在已配对的每道题上输出 ID 全等，逐题评分也一致。MMLU 全量尚无配对结果。

| 部署与任务 | 配对进度 | 原生 A | 插件 B | 准确率变化 / 相对变化 | 原对变错 | 每组输出 token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64K HumanEval | 164/164 | 160，97.5610% | 160，97.5610% | 0 个百分点 / 0% | 0 | 42,138 |
| 64K GSM8K | 1,319/1,319 | 1,249，94.6929% | 1,249，94.6929% | 0 个百分点 / 0% | 0 | 486,489 |
| 32K GSM8K | 768/1,319 | 727，94.6615% | 727，94.6615% | 0 个百分点 / 0% | 0 | 278,901 |

- HumanEval 两组未通过的题目均为 116、127、140、145。116 达到输出上限，另三题正常停止。隔离执行超时为零。第 129 题两组均通过。
- 32K GSM8K 两组各有 33 道解析后答错，8 道截断未解析。计入分母，余 551 题。两档题目重合，分开报告。
- yyp 物理 2–5，TP4，Qwen3.8-27B BF16，vLLM 与 vLLM-Ascend 0.30.0，原生 MTP1、APC、FULL_DECODE_ONLY。各档使用对应的独立插件。题目按原始长度、单并发、贪心、关闭思考、正常 EOS、最多生成 2,048 个 token。两档部署名称指各自的服务配置。单并发没有触发混合预填充接管，不能据此判定 BS32 无损。
- BS32 同时放行、固定输出 512 的历史整模单轮分别为 132.2829 → 146.2354 和 37.8175 → 43.7179 token/s，提升 10.55% 和 15.60%，相对 10% 门槛的墙钟余量为 0.558 秒和 19.087 秒。正式配对各 0/3。自由调度分别 22/32、5/32 请求逐 token 一致。同序原生复核已解释该轮分歧，详见 [64K 同序](PAPER155.md) 和 [32K 状态](PAPER156.md)。自由调度的输出差异仍需单独解决。

## 判题故障与恢复

64K 第 12 片 A 在 23:41:10 UTC 释放设备，36 条请求正常结束。隔离判题器对 HumanEval/129 返回 unsupported_import，原队列报错退出，32K 关联队列随即停止。保留两份 failure.json 和两个失败进程的启动记录。不能将这题记错、删去或直接按通过处理。

[判题器复验](he158.py)先验证旧运行时和原始源码哈希，只在原机新副本的启动阶段加入标准库 heapq 的预加载，校验模块及其本地扩展的 SHA-256。逐字核对其余内容。保持原始答案、测试用例、判定、3 秒执行时限、CPU 和内存限制以及 seccomp 规则。164 道官方参考实现全部匹配，另通过错误答案、临近时限、执行超时、启动超时及六项隔离检查。生成答案只进入已复验的隔离进程。

[重新判分](rescore158.py)用相同的隔离进程分别重判前 128 道 A 和 B，与原有两份完整记录逐项一致。末 36 题 A 直接复用原始模型输出，B 仅执行一次。两组均为 34/36。未修改模型、插件、输入、答案提取规则和原始安装包。

| 新增配对（UTC，12 月 23 日至 24 日） | A | B | 各答对 | 每组输出 token |
| --- | --- | --- | ---: | ---: |
| 32K GSM8K 512–639 | 21:51:35–22:12:04 | 22:32:16–22:53:11 | 121/128 | 46,397 |
| 64K HumanEval 0–127 | 22:12:10–22:27:06 | 22:53:22–23:08:25 | 126/128 | 30,596 |
| 32K GSM8K 640–767 | 23:13:37–23:33:22 | 23:46:46–次日 00:06:47 | 118/128 | 43,977 |
| 64K HumanEval 128–163 | 23:33:31–23:41:10 | 次日 00:07:06–00:14:47 | 34/36 | 11,542 |

## 接续与复核

[一次性恢复](recover158.py)仅补 32K 第 5 片 B，已完成。[新队列](queue158.py)从 64K 第 12 片 B 续跑，之后在两档间轮转。每次单独通过 MAIN 准入，结束即释放。同一部署间隔至少 310 秒，原始授权、等待预算、启动标识与拒绝重发检查保留。历史失败脚本和控制器均不重启。00:16 UTC 32K 第 6 片 A 已进入 MAIN，64K 下一项是第 13 片 MMLU。按原预算每组预留 9,866 秒运行及 1,010 秒验证和交接时间，MMLU 新配对须剩余超过 21,752 秒。总授权止于 2026-12-24 09:03:02 UTC，全量未完成时保留断点。

原机在本提交的仓库根执行以下只读核对。比对两份独立摘要、判题版本及每条原始回执。脚本不占用设备，也不再执行生成代码。控制器和判分脚本供核对当时行为，禁止重发已执行的 arm。

```bash
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export PYTHONDONTWRITEBYTECODE=1
F="$PWD/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
D=/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr
W="$D/tw151-q32.5V4GBBzv"
Q="$D/tw156-verified.C7MzTP7p/result.json"
R="$D/tw142-verified-012.zSVTCSsC/result.json"
echo "b13ede07814e5b8ff792b2d0fdaf2543603f9e5e88f630fefa16f7673f2ee18c  $Q" | sha256sum --quiet -c -
echo "7c3a5448189dc55ade2e3c895a7bb3a69bea7db987070cb408325322ec0ec414  $R" | sha256sum --quiet -c -
cd "$W"
PYTHONPATH="$W:$F" /usr/bin/python3.11 -B -m cohort156 "$D" 6 | cmp - "$Q"
cd "$F"
/usr/bin/python3.11 -B cohort144.py "$D" 13 --diagnose | cmp - "$R"
Y="$D/tw142-queue.utN3uESI"
H="$D/tw158-he.brOsyfYa"
C="$D/tw158-check.IWtS8JBV"
B5="$D/tw158-b5.EWGGViB5"
NEXT="$D/tw158-next.b0pdTqwx"
for d in "$H" "$C" "$B5" "$NEXT";do
  (cd "$d";sha256sum --quiet -c launch.sha256)
done
(cd "$C";sha256sum --quiet -c checks.sha256)
cmp "$F/he158.py" "$H/he158.py"
cmp "$F/rescore158.py" "$C/rescore158.py"
cmp "$F/recover158.py" "$B5/recover158.py"
cmp "$F/queue158.py" "$NEXT/queue158.py"
/usr/bin/python3.11 -B - "$Y" "$H" "$C" <<'PY'
import json,sys,hashlib,collections
from pathlib import Path
y,h,c=map(Path,sys.argv[1:])
def read(f):return json.loads(f.read_bytes())
fixture=read(h/"fixture.json")
assert fixture["status"]=="PASS" and fixture["whole_suite_matched"]==164
assert fixture["isolated_wall_seconds"]==3 and fixture["identical_kernel_policy"]
assert all(fixture[x+"_control_passed"] for x in ["timeout","wrong","late"])
assert hashlib.sha256((h/"fixture.json").read_bytes()).hexdigest()=="a8efe443b6d7cfc32642bbc95b7dece216cf9b749f0890ba5c2eb538fe1d6ff4"
assert hashlib.sha256((h/"worker158.py").read_bytes()).hexdigest()==fixture["worker"]["sha256"]
rows={}
for a in "AB":
  rows[a]=[]
  for n in (11,12):
    v=read(y/f"part-{n:03d}"/(a+".score.json"))
    if n==11 or a=="A":assert v==read(c/f"{n:03d}{a}.json")
    rows[a].extend(v["scored"])
  assert [x["ordinal"] for x in rows[a]]==list(range(1319,1483))
  print(a,dict(collections.Counter(x["protected"] for x in rows[a])),
        [(x["ordinal"]-1319,x["finish"]) for x in rows[a] if not x["correct"]],
        sum(x["length"] for x in rows[a]))
print("equal rows",sum(x==z for x,z in zip(rows["A"],rows["B"],strict=True)))
PY
```
