# 在三片 TokenWeave 上交错执行矩阵乘和 SwiGLU

[HyperParallel-MoE 第 4.2 至 4.5 节](https://arxiv.org/html/2605.23764v1#S4.SS4) 把相邻分片的矩阵任务与向量任务放入不同队列，按照行分片和数据依赖推进。论文在昇腾 A3 训练多专家模型，用常驻任务执行器调度。这里仅检验其中的 FFN 前向依赖，使用 yyp 910B4 上现有的 BF16 线性层、SwiGLU 和 NPU 流。没有专家路由、常驻执行器、新算子或新模型权重。

## 先量机会

[Q32 四帧](tw_inputs.py) 来自原机 Qwen3.8-27B、vLLM-Ascend 0.30.0、TP4、MTP1 和 APC、32,768 输入、512 输出、BS32。步骤 17、35、48、55 的有效行数分别是 7184、7200、7722、7218，使用现有三片、ALT 内部残差直传和原有的十二区间归约规则。每段止于下一层 Q 投影。没有执行 Attention、GDN、VTC 写回、采样或 HTTP。

按[上一轮计时诊断和覆盖估计](norm24.md)，在每步 63 段、两档 68 和 272 个合格步的假设下，要给整模吞吐额外贡献 1%，Q32 和 Q64 分别需要每段净省约 0.261 和 0.225 ms。这里直接用 Q32 的 0.261 ms 筛选。Q64 需要另外采集真帧并重算预算。

1. 运行原版三片 A，每帧两次预热、十二次观测。仅在主流上的三次 SwiGLU 各自前后加入设备事件。每次先对同一秩三片时间求和，再取四秩最大值。各帧取十二次的中位数，按首片行数 2304 和 2688 分组并取组内各帧中位数的中位数。事件区间可能包含主机提交或资源争用，不能把它当作必然可消去的时间。
2. 四秩通过整数纳秒 MAX 归约取得同一组门槛数据。两组都小于 261000 ns 时，立即结束，保留全部四帧的 672 项输出核验。任一组达到时，在同一轮 TP4 工作进程中重新逐帧加载相同输入并比较三个方案。每次只保留一帧输入。
3. 审计从各秩原始时间重新计算是否应放行，核对实际执行的阶段、帧身份和样本数。缺阶段、多跑一轮、时间无效、四秩不一致均拒绝。

## 三个方案

U、S、D 分别表示 GateUp、SwiGLU、Down，下标为 0 至 2 的现有行分片。保留原始十二分区置换、第一轮和第二轮归约的分片顺序、归约流、归一化、Q 和残差消费。

| 方案 | 主流次序 | 独立激活流 |
|---|---|---|
| A 原版 | U0 S0 D0 U1 S1 D1 U2 S2 D2 | 无 |
| C 改序 | U0 U1 S0 D0 U2 S1 D1 S2 D2 | 无 |
| B 交错 | U0 U1 D0 U2 D1 D2 | U 完成后执行相应的 S，D 等待相应 S |

B 最多同时持有两片尚未消费的 GateUp。主流在 S 完成后才释放其输入。主流读完 S 的输出后，向激活流发回事件再释放输出。异常时双向交接两个侧流，保留已提交的集合通信并向上抛错。正常计时沿用 [XY23](xy23.py) 的连续六次调用和深度二的队列。同步、额外发射、显存分配、推迟 Down 对归约隐藏的影响均进入整段对照。控制臂和候选臂使用同一份计算代码生成 C/B，只由是否传入额外流区分。事件依赖允许并发，实际是否存在硬件重叠还需设备时间线核对。

- 先对三臂逐项检查原机保存的 11 项 BF16 投影、归约、归一化、残差和激活。该次核验在独立副本上进行原位归约，从而保留归约前的证据。随后各臂先核验保留六次全部输出的一组，再做两组预热及十二组计量。每组结束后检查末次 res2、norm2、q。要求逐位全等且有限，任一秩失败即共同停止。全部运行时共 4080 项检查，含首段 672、额外中间量与输出 528、留存组 864 和计时组末次 2016。
- 六种运行顺序在十二组计量中各出现两次。取最慢秩设备时间和墙钟时间并分别除以六。报告 B 对 A 的净变化、B 对 C 的交错增量及 C 对 A 的改序变化。配对节省为对照减候选。保留原始样本索引，按两种相对顺序分别统计中位数。
- 每帧 B 对 A、B 对 C 均需在两种时钟下各至少赢 7/12、配对节省总体中位数及两个顺序的中位数都为正、常规峰值不增，才标为独立留出复测候选。全留存峰值另列。不得以局部速度代替整模吞吐、自由调度逐 token 或三轮正式对照。

## 复核步骤

沿用 [PAPER23](PAPER23.md) 的 R、D、G 及 MAIN。原有运行目录不覆盖，RAW 留原机。工作目录使用独立私有路径。下列命令只生成冻结计划。

```bash
set -euo pipefail
set -C
umask 077
export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
C="$R/q38tw-frame03.RBT4Om1Z/candidate"
src="$G/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
work=$(mktemp -d "$D/tw24hyper.XXXXXXXX")
cd "$work"
for f in depth_replay.py depth_owner.sh tri_tree22.py tri21_flow.py xy23.py xy23_owner.sh hyper24.py hyper24_owner.sh; do
    cat "$src/$f" > "$f"
done
bash -n hyper24_owner.sh
python3 -B hyper24.py "$C" > plan.json
pin=$(python3 -c 'import json; print(json.load(open("plan.json"))["pin"])')
```

[hyper24_owner.sh](hyper24_owner.sh) 由 MAIN 的新 TP4 阶段调用。六个位置参数依次为同镜像 Python、C、pin、Q38_TW_LIB、Q38_FFN_LIB 和 Q38_VARIANT。释放物理 2–5 卡后，检查 owner 的退出码及 SHA256SUMS。运行 `python3 -B hyper24.py "$C" "$owner/results" --pin "$pin"`，只向新路径写审计报告。先看 `budget.run_pairs` 和 `frames[].swiglu_ms`，放行后再看 `frames[].pairs` 与 `candidate_for_holdout`。

工具目录下用 `python -B -X utf8 -m unittest -q test_hyper24 test_xy23` 做 CPU 契约核验。模拟时钟只验证调度及审计逻辑。
