# 两档预填充筛选与 PRESERVE 真帧实验

## 先看可省的时间

固定 Qwen3.8-27B BF16、TP4、vLLM 与 vLLM-Ascend 0.30.0、原生 MTP1 和 APC、BS32 同时放行、输出 512。A 的数据来自[原生 Q32](../mixed_q38_20261218/README.md)与[原生 Q64](../../../sparse-prefix-ascend/APC_HEADROOM_030.md)。用 `python3 -B budget.py` 复算。各项时间对应一次诊断，不能作为正式三轮。

| 档位 | A 墙钟 / 混合步秒 | 混合步数 | 吞吐 +30% 需省秒 | 全由混合步承担时需减少 | 每个混合步需省 ms |
|---|---:|---:|---:|---:|---:|
| Q32 | 123.856 / 87.719 | 70 | 28.582 | 32.58% | 408.32 |
| Q64 | 433.239 / 363.740 | 297 | 99.978 | 27.49% | 336.63 |

- 两档原生 APC 后的上下文行分别为 532,480、2,097,152。按 64 层的 GateUp 和 Down，单秩每行每层 `2 × 5120 × (8704 + 4352)` 次浮点运算，合计各约 4.56、17.94 PFLOP。仅计主模型上下文密集乘加，未计 MTP、激活或重算。
- [已有 8,660 个真实 MatMul](../flashinfer_030_20261218/GEMM.md) 中，两种混合形状 M=3,616/3,632 的五类宽投影独占设备跨度 38.495%/37.674%。第一种形状的 GateUp 与 Down 共约 174.33 ms，对照 249.805 ms 宽投影，折算约 26.86%。**当前两档没有对应的完整同形状线性层时间占比**。仅作敏感性分析，若第一种比例迁移到两档全部混合步，完全去掉这两处投影也只省约 23.57/97.72 秒。若改五类宽投影且额外开销为零，单独达标仍需局部约 6.51/3.50 倍。以上不能当作实测上限。
- [Q32 九个插桩步](../mixed_q38_20261218/README.md)测得 GDN 核心 11.44%、注意力前向 11.08%，其中 FLA 5.24%、FIA 10.77% 已包含在各自外层。假设两处完全互斥且比例可迁移，全部消掉约省 19.75 秒，仍低于 28.58 秒。该轮采样步从 10.990 秒增至 14.859 秒，不外推到 Q64，也不与旧 MatMul 份额相加。FIA v2 的效果随执行顺序反转，GDN head-first 的单轮整模墙钟只省 1.365 秒。
- [SlimPrefill §2](https://arxiv.org/html/2612.10178v1#S2) 确实减少预填充通道运算，但依赖训练选择通道并执行缩窄后的前馈层，缺乏当前权重上逐项无损的依据。[已测 BF16 MatmulAllReduce](../../../../.agents/history/20261229/HANDOFF.md#L1273-L1280) 即使有局部收益，每秩仍出现百万量级位差。保留两项否决。

## 本轮只验证权重预取的增量

[PRESERVE 算法 1](https://arxiv.org/pdf/2501.08192#page=6) 在通信期间预取后续权重或 KV 到缓存。这里仅验证权重路径。每个归约阶段仅在首片发一次 `torch_npu.npu_prefetch(weight, None, 33554432)`，分别取 GateUp 和下一层 QKV/QKVZ 权重的前 32 MiB。按原机已核对的 eager 接口执行。固定字节预算是局部适配，未实现论文的整图扫描、KV 预取或按实际 L2 容量选取完整矩阵。保留原算术量及归约次序，只可能省等待时间。长预填充里大矩阵复用高，同时读权重也可能挤占通信带宽。

沿用 [FFN 回放](../reformer_20261218/)与 [TokenWeave](../tokenweave_20261218/PIPELINE.md) 的 Q32 四帧。比较原生、原生加预取、两流、两流加预取。预取独立流在归约前等待投影，归约流等待预取完成后才归一化。所有新增发射和等待均含在计时区间。每组先对照采集时服务的 11 项真实 BF16 位型并要求有限。两组预热及 8 组均衡次序配对逐次核对三项输出，求四秩最慢时间再算配对差。额外跟踪的事件重叠仅表示提交区间交叠，无法证明 L2 命中。

`screen_native` 与 `screen_weave` 独立检查四帧各至少 6/8 胜，两种先后顺序各自节省中位数大于零，峰值不增，两个预取窗口在各帧的四秩重叠中位数均大于零。未通过即暂停这一配置。通过后还需看绝对幅度。若仅按两档已知可进入两流的 68/272 步、每步 63 层计，想给整模贡献 1% 吞吐也需平均每层省 0.286/0.250 ms。若明显达不到，不建议单独占用整模验证窗口。Q64 需要独立采集和复核，不能把 Q32 的结果代入。

## 复核命令

原机 P 是只放入 `preserve.py` 和 `preserve_owner.sh` 的新目录。F 是已固定的 FFN 回放目录，含原版 `tw_stream.py`。R、D、TAG 和调度参数沿用原机 MAIN。CPU 契约测试运行 `python -B test_preserve.py -v`。既有文件及 SHA 保持不变。

```bash
set -euo pipefail
umask 077
export Q38_FFN_LIB="$F" Q38_TW_LIB="$D/tw35"
C="$R/q38tw-frame03.RBT4Om1Z/candidate"
(cd "$C/.." && sha256sum --quiet -c SHA256SUMS)
plan=$(mktemp "$P/plan.XXXXXXXX.json")
python3 -B "$P/preserve.py" "$C" > "$plan"
pin=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["pin"])' "$plan")

ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python3 -B "$ADMIT" --config "$CONFIG" --wait-seconds 1200 tp4 "$TAG" -- \
  timeout -k 45s 600s bash "$P/preserve_owner.sh" "$EXACT_IMAGE_PY" "$C" "$pin" "$Q38_TW_LIB" "$Q38_FFN_LIB"

# T 取该次 MAIN 的唯一证据目录。超时先查原作业终态。
(cd "$T" && sha256sum --quiet -c SHA256SUMS)
report=$(mktemp "$P/report.XXXXXXXX.json")
python3 -B "$P/preserve.py" "$C" "$T/results" > "$report"
cat "$report"
```
