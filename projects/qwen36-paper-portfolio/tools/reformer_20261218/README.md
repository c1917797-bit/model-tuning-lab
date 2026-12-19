# Reformer 的前馈分块能否降低 TokenWeave 的峰值显存

## 假设与边界

[Reformer 式 (10)](https://arxiv.org/pdf/2001.04451#page=6) 利用前馈层各位置互不依赖的性质，分块计算并释放中间激活。这里迁移的是这一机制，保留 Qwen 原有注意力、GDN、残差、权重与精度。实验不涉及 Reformer 的可逆层、LSH 注意力或反向传播。

另一个候选 [XY-Serve §§5.1–5.3](https://arxiv.org/html/2412.18106v1#S5) 需要虚拟补齐、选择性读写和按形状选择核间任务次序。vLLM-Ascend 0.30.0 的[普通 BF16 线性层](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/ops/linear.py#L46-L51)调用 `F.linear`，[激活层](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/ops/activation.py#L33-L36)使用 `npu_swiglu`。这些接口未暴露论文所需的片上控制。在 Python 层补零会引入额外显存和复制，无法据此验证 SmoothGEMM。

本实验沿用原机的 GateUp、SwiGLU 和 Down。每片按行分块，每块上限预设 1,536 行，使 GateUp 和激活两个 BF16 张量合计不超过 38.25 MiB。按原序将 Down 复制入整片缓冲，再按原几何做一次归约。复制、额外的算子启动及重新读权重的代价全部计时。若实际峰值发生在归约、输出恢复或其他阶段，分块即使能降低前馈激活占用，也可能没有服务价值。

## 固定对照与判据

用[既有采集和流水](../tokenweave_20261218/PIPELINE.md)的四个 Q32 混合步，模型为 Qwen3.8-27B BF16，vLLM 与 vLLM-Ascend 0.30.0，MTP1、APC、32K/512、BS32。步骤 17、35、48、55 对应层 3、2、19、14，行数分别为 7,184、7,200、7,722、7,218。物理 2–5 映射为逻辑 0–3。四组独立对照如下。

| 组 | 流水 | 前馈层 |
|---|---|---|
| native | 原生整块 | 原始整片 |
| blocks | 原生整块 | 分块 |
| weave | 两片双流 | 原始整片 |
| weave_blocks | 两片双流 | 每片内分块 |

- 两个计时对照直接调用已固定摘要的 `tw_stream.compute`。两个候选仅变更前馈区间，保留完全一致的两次归约、归一化、事件、12 区间划分和恢复次序。CPU 测试核对源码差异和实际调用顺序。
- 启动前使用 `tw_inputs.plan` 校验采集身份、配置、服务正常退出、全部私有权重及 19 项张量摘要。各秩加载时再次核验本地原始字节并恢复权重格式。所有组都直接对照服务真实的 11 项输出，要求有限且 BF16 位型完全一致。任一秩失败即共同停止。计时和额外显存检查逐次复核归一化输出、残差和下一层投影。
- 每个真实形状预热 2 组，随后按平衡顺序做 8 组。各组采用 4 秩最慢 NPU 事件时长，报告中位数、配对时差中位数和胜场。显存按各秩调用前已分配量为基数，统计净峰值，再取全部计时样本和四秩中的最大值。单独在无计时回放记录两片前馈结束、下一次投影之前的峰值。该读数包含更早的投影和归约。两项均为 PyTorch NPU 分配器口径，不等于整卡 HBM、KV 可用块或并发数。
- 关键增量为 `blocks_on_weave`，正值表示分块节省时间或显存。四帧均通过逐位检查，且每帧完整投影链净峰值下降、配对耗时中位数未增加，才建议下一阶段服务验证。若只省中间激活或引入更高完整链耗时，停止当前组合。需要独立的 Q64 和长程服务证据。此处不给出吞吐、TTFT、TPOT、E2E 或准确率结论。

## 在原机复核

本地检查用 `python -B test_ffn.py -v`。仅在原始授权主机使用真实帧，保留原始张量和权重。F 为新建私有目录，放入本目录的 `ffn_flow.py`、`ffn_replay.py`、`ffn_audit.py`、`ffn_owner.sh` 以及[原版 tw_stream.py](../tokenweave_20261218/tw_stream.py)，使用 LF 行尾。R、D、ADMIT、CONFIG 和 EXACT_IMAGE_PY 沿用[原机器执行入口](../tokenweave_20261218/PIPELINE.md)。MAIN 使用唯一 TAG 和权威租约，完成租期、资源和共用锁检查后才能执行 TP4 段。准备和审计不占卡。

```bash
set -euo pipefail
umask 077
export Q38_TW_LIB="$D/tw35"
C="$R/q38tw-frame03.RBT4Om1Z/candidate"
(cd "$C/.." && sha256sum --quiet -c SHA256SUMS)
plan=$(mktemp "$F/plan.XXXXXXXX.json")
python3 -B "$F/ffn_replay.py" "$C" > "$plan"
pin=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["pin"])' "$plan")

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
python3 -B "$ADMIT" --config "$CONFIG" --wait-seconds 1200 tp4 "$TAG" -- \
  timeout -k 45s 600s bash "$F/ffn_owner.sh" "$EXACT_IMAGE_PY" "$C" "$pin" "$Q38_TW_LIB"

# T 取上一步生成的原始证据目录。连接超时时先核对终态。
(cd "$T" && sha256sum --quiet -c SHA256SUMS)
report=$(mktemp "$F/audit.XXXXXXXX.json")
python3 -B "$F/ffn_audit.py" "$C" "$T/results" > "$report"
cat "$report"
```

失败时保留新作业的输出。非零退出、缺秩、核验失败或证据有变动都不能作为成功结果。该脚本不安装插件，不启动模型，不修改调度器，无新算子。
