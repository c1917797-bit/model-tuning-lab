# 维护者接续 · 2026-12-14

## 0. Status

本分支的维护规则已更新。未确认新的整模正收益。设备授权、作业状态和时间窗口
以当前任务及目标机回执为准。[历史交接](HANDOFF.before-20261214.md)仅用于追溯。

## 1. North Star

在用户确认的生产基线上寻找可复核的无损整模加速。独立报告指定论文的复现结果。

## 2. Current Focus

[Qwen3.8-27B 实验约定与证据](workstreams/qwen36-damp-ascend-20261006/YYP_REPLAY_20261213.md)。
本实验按 BF16、vLLM-Ascend 0.30.0、原生 MTP1、TP4、32768/512、并发 32 比较。
原数值与 34 路长程先过，再做三轮交错配对。吞吐增幅中位数达到 15% 后才测任务精度。

## 3. Recent Progress

四步版三轮吞吐中位数下降 3.92%。连续两步通过仅覆盖 L0 的对应位置。
设备 FP64 等价失败，保留独立 CPU 判定。v1.8 有输出首差和退出异常，不能用于正式配对。
[原生阶段预算](workstreams/qwen36-damp-ascend-20261006/HANDOFF.md)说明单靠满批纯解码不足以达到目标。

## 4. Current Action

先读[选路与接续](skills/ascend-inference-tuning-loop/SKILL.md#选路与接续)，对照最新实验终态、
实际载入规则和版本。核实原生重复性，区分已测总时长和可消除的关键路径时间。

## 5. Next Actions

获准实验时先排查混合阶段可消除的主机等待、同步或重复搬运，按实测选一个变量。
保留计算语义和生产保护。BOLE 若有消除选态交接开销的实质改动，
先复测同输入总区间和独立数值。两个方向分别记录，按证据切换。

## 6. Validation Commands

```sh
bash scripts/validate-mst.sh
python3 -B .agents/skills/ascend-inference-tuning-loop/scripts/test_throughput_budget.py
```

这两项只检查维护规则结构与预算逻辑，未测 NPU 性能。

## 7. Do Not Do

禁止沿用历史租约、混用不同实现的正确性和性能、用任务容差放宽数值门槛或用均分掩盖退化。
不覆盖其他分支的独立改动，不上传私有源码、RAW、凭据、权重或完整日志。

## 8. Recovery / Resume Commands

```sh
git status --short --branch
git log -8 --oneline --decorate
```

核对项目级和分支交接、实际回执与归属，先查原作业终态再决定是否重试。
不能确认的结果记录为待核，未启动的评估记录为未测。
