# 两档 HumanEval 全量通过，MMLU 按原协议续跑

[验收目标](../../../../.agents/INFERENCE_GOAL.md) · [本次回执](../../../../.agents/experiments/exp-20261224-tokenweave-humaneval-and-renewal.yaml) · [64K HumanEval](PAPER158.md) · [双档 GSM8K](PAPER162.md) · [插件安装](PAPER150.md)

2026-12-24 UTC，yyp 910B4 物理 2–5，TP4，Qwen3.8-27B BF16，vLLM 0.30.0+empty、vLLM-Ascend 0.30.0，原生 MTP1、APC、FULL_DECODE_ONLY。各档 A 使用安装版，B 增加对应的独立 wheel。

## 全量精度

| 部署 | 任务 | 原生 | 插件 | 损失百分点 / 相对损失 | 原对变错 | 每组全等输出 token |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 32K | GSM8K | 1,249/1,319，94.69% | 1,249/1,319，94.69% | 0 / 0% | 0 | 486,489 |
| 64K | GSM8K | 1,249/1,319，94.69% | 1,249/1,319，94.69% | 0 / 0% | 0 | 486,489 |
| 32K | HumanEval | 160/164，97.56% | 160/164，97.56% | 0 / 0% | 0 | 42,138 |
| 64K | HumanEval | 160/164，97.56% | 160/164，97.56% | 0 / 0% | 0 | 42,138 |

32K 原生与插件前 128 题均通过 126 题，末 36 题均通过 34 题。四个作业均退出 0。两组在相同的 116、127、140、145 号题未通过，116 达到输出上限，隔离执行超时为零。第 129 题在两侧均通过。首批原生 05:40:23–05:55:12，插件 06:00:35–06:15:25。末批原生 06:20:40–06:28:12，插件 06:33:29–06:41:12。监控中断时按进程起始时钟确认作业仍在运行，没有重发。沿用 S158 隔离判题，离线复核校验原始请求、输出、清单与判题记录，不重新执行模型生成的代码。

任务评测为原题长、单并发、贪心、关闭思考、正常 EOS、最多 2,048 个 token。两档分别评测，未合并重叠题目。单并发没有触发混合预填充。07:11 UTC 时 32K MMLU 正在第一组，64K 已配对 256/14,042，两组输出全等，冻结首行规则均为 6/256，有 248 题未解析。保留 [S160 的评分诊断](PAPER160.md)。

BS32 同放、固定输出 512 的历史单轮分别为 132.2829 → 146.2354（+10.55%）和 37.8175 → 43.7179（+15.60%）token/s。相对 10% 目标分别余 0.558 与 19.087 秒。正式各 0/3，自由调度逐 token 全等 22/32 和 5/32。原数值、状态与无损要求保留。

## 续跑和回收

- [原窗口第 014 片](slot163.py)仅在 S161 正常因预算停止、013 已配对且时间足够时准入。相同题目在 64K 两组耗时 970、968 秒。外层时间限制 1,070 秒，等待 10 秒，终止宽限 95 秒。两组间保留 310 秒，其中包含首组离线判分。扣除 180 秒清理时间后，分别要求剩余时间严格大于 3,160、1,745 秒。未启动时交给续期队列。
- 用户从原截止续期 48 小时，北京时间 12 月 24 日 17:03:02 到 26 日 17:03:02。单独目录保留原 MAIN、共享调度状态与锁。原窗口配置保持原样。新窗口以 UTC 与 CLOCK_BOOTTIME 较晚的起点和较早的终点为准。TP4 仅在各自获准阶段独占，结束立即释放。
- [续期入口](renew164.py)沿用已校验的两份冻结目录、实际加载代码、原题顺序和计分器。32K 和 64K 各自保留任务间隔，交替在 MAIN 提交 A32、A64、B32、B64，各阶段独立回收。前序异常、重复 owner、退化或时间不足时停止。每个 profile 的证据保存在新目录下的 32 或 64 子目录，原始作业保存在窗口根。新窗口仅在原进程确认退出且完整配对复核后接续，不能用启动日志充当成功。
- 07:09 UTC 检查两档第 015 片的 A/B 配置，原生无插件，候选有插件。07:10:46 启动等待，07:11:12 确认提前上卡被拒绝。本地共 123 项测试通过。新窗口的首次真实执行和后续成绩须从新回执核对。

## 原机复核

在 yyp 仓库根目录执行以下只读检查。恢复前结合 identity.json 中的 PID 与启动时钟、queue.log、终态文件以及 MAIN 原始回执判断，不重复提交。

```bash
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 PYTHONDONTWRITEBYTECODE=1
F="$PWD/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
D="/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr"
W="$D/tw151-q32.5V4GBBzv"
T="$D/tw163-last.15MCbwMj"
N="/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-48h-20261224T090302Z.xcQBvQAK"
Q="$D/tw163-verified.WRhXahof/result.json"
R="$D/tw142-verified-014.R4uyC491/result.json"
echo "1fdc435ad1d6147540d157d35bf2075e25b9411f9771040022dfb3b001909a98  $Q" | sha256sum --quiet -c -
echo "b2a3243e7fdc0c4b9127ffb28f45c3a22a3b716361af1bfe69aecbe8b85f1f60  $R" | sha256sum --quiet -c -
(cd "$W"; PYTHONPATH="$W:$F" /usr/bin/python3.11 -B -m cohort156 "$D" 13 | cmp - "$Q")
cd "$F"
/usr/bin/python3.11 -B cohort144.py "$D" 15 --diagnose | cmp - "$R"
(cd "$T";echo "afd68c2c4bff6126e03e325889201970e53d8ac47d9bc8af6ffd99c4d369bc49  launch.sha256"|sha256sum --quiet -c -;sha256sum --quiet -c launch.sha256)
(cd "$N";echo "b68cf49939a203cf0f90c377cb241ba7402f17e578cedc6824d6ca3748c1f01c  launch.sha256"|sha256sum --quiet -c -;sha256sum --quiet -c launch.sha256)
cmp slot163.py "$T/slot163.py"
cmp renew164.py "$N/renew164.py"
/usr/bin/python3.11 -B -m unittest test163 test164
cat "$N/identity.json"
tail -3 "$N/queue.log" | cut -c1-160
```
