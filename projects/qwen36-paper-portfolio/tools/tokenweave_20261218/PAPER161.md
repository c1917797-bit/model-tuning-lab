# 32K 任务精度的自动交接

[验收目标](../../../../.agents/INFERENCE_GOAL.md) · [本次回执](../../../../.agents/experiments/exp-20261224-tokenweave-q32-quality-handoff.yaml) · [最近完整配对统计](PAPER160.md) · [交接程序](queue161.py) · [测试](test161.py)

2026-12-24 03:36 UTC，yyp 物理 2–5 卡，Qwen3.8-27B BF16，vLLM 与 vLLM-Ascend 0.30.0，TP4，原生 MTP1、APC、FULL_DECODE_ONLY。插件和安装版保持原样。**只核验交接准备，尚未新增已配对的精度成绩。**

- 32K GSM8K 两组 968/1,024，已配对的输出逐题一致。第 008 片 A 运行中。64K 两组 GSM8K 1,249/1,319、HumanEval 160/164。64K MMLU 仅配对 256/14,042，两组输出完全相同，冻结首行判分均为 6/256，有 248 题未解析。保留原判与独立格式诊断，不能以这一分数确认全量精度。
- 任务精度按原题长、单并发、关闭思考、贪心、正常 EOS、最多 2,048 个 token。不能覆盖 BS32 的混合预填充。32K、64K 自由调度分别 22/32、5/32 请求逐 token 一致。BS32 固定输出 512 的历史单轮分别为 132.2829 → 146.2354（+10.55%）和 37.8175 → 43.7179（+15.60%）token/s。正式配对各 0/3，最终要求两档各三轮中位数 ≥10% 且无损。

## 如何避免精度队列过早停止

原队列仅 HumanEval 第一片就要求两组一共预留 14,840 秒。原机核对两种部署的题目规格、已有计分回执、起止时钟、退出码和 164 题判题环境。以下时间仅用于外层准入，不代替 32K 的真实测量。计时单位为秒。

| 32K 片号 | 任务 | 题数 | 同题 64K A / B | 原单组预算 | 新单组预算 |
|---|---|---:|---:|---:|---:|
| 11 | HumanEval | 128 | 896 / 903 | 6410 | 1500 |
| 12 | HumanEval | 36 | 459 / 461 | 2270 | 1500 |
| 13 | MMLU | 128 | 2097 / 2099 | 9866 | 2894 |
| 14 | MMLU | 128 | 970 / 968 | 9866 | 1500 |

取两组较慢耗时乘以 1.35 向上取整，加 60 秒，再限制在 1,500 秒与原预算之间。每组另预留 1,010 秒用于清理、核验和交接。两组均有余量才允许启动 A。原机授权截止 2026-12-24 09:03:02 UTC，另留 180 秒保护。若估时不足，整组保留失败记录并停止，不能用部分结果代表完整判分。单次 HTTP 限时和 HumanEval 隔离判题 3 秒限时保持原样。

S158 的 2526151 / 712715707 运行时，新进程 2554417 / 714073832 仅等待，不占设备。须核实前序已退出、两档预算停点、32K 010B 交接和前序配对成功。然后按 MAIN 逐组申请，释放后等待 310 秒，沿用同一评分器。任何身份不符、前序失败、已有同名作业、分数回退或时间不足都停止。此程序只适用于当前窗口，切勿在新窗口重用旧身份。

## 只读复核

在 yyp 仓库根目录执行下列命令，检查已封存的配对统计、程序和当前交接日志。数据、原始回答及隔离执行记录留在原机。检查时结合进程启动时钟及 failure.json、terminal.json 确认状态。控制器启动不等于判分成功。

```bash

set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export PYTHONDONTWRITEBYTECODE=1
F="$PWD/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
D=/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr
W="$D/tw151-q32.5V4GBBzv"
Q="$D/tw156-verified.F4BXdGo1/result.json"
R="$D/tw142-verified-014.R4uyC491/result.json"
echo "62455ebe360a59d58ab44e1e925499618ba2d6deb923f6854a56e53f4a2be2e2  $Q" | sha256sum --quiet -c -
echo "b2a3243e7fdc0c4b9127ffb28f45c3a22a3b716361af1bfe69aecbe8b85f1f60  $R" | sha256sum --quiet -c -
cd "$W"
PYTHONPATH="$W:$F" /usr/bin/python3.11 -B -m cohort156 "$D" 8 | cmp - "$Q"
cd "$F"
/usr/bin/python3.11 -B cohort144.py "$D" 15 --diagnose | cmp - "$R"
cmp queue161.py "$D/tw161-tail.Bgk3t8QA/queue161.py"
/usr/bin/python3.11 -B -m unittest test161
cd "$D/tw161-tail.Bgk3t8QA"
echo "c0375f47afac9012d448759380a506a4dea66d4e53e11690ba69ef4c6e0c289a  launch.sha256" | sha256sum --quiet -c -
sha256sum --quiet -c launch.sha256
cat identity.json
tail -3 queue.log
```

本地 Python 3.12 共 109 项测试通过。其中 5 项检查交接预算、等待、异常停止和提交边界。原机实际停止点和下一组验收须从后续回执确认。
