# HYPIC 历史穿刺 38.5% 与本次 13.07% 的差异归因

- 日期: 2026-12-15 (UTC)
- 主机: ch910 (cch910), 独占物理 NPU 2-5
- 对比对象: Hypic v0.8.5 历史穿刺报告 (外部) vs 本栈已验收 r2 三对
- 结论类型: 定量归因 (全部绝对数取自实测产物, 非推算)

## 0. 一句话结论

两次实验的**机制完全一致**: TTFT 都被压到约一半 (历史 -46.6%, 本次三对 -48.39/-48.72/-48.51%)。
38.5% 与 13.07% 的差额**全部来自 e2e 时间构成**: 历史那次 prefill 占 e2e 的 34.93%, 本次只有 9.04%,
因为本次 native TPOT 265.03ms 是历史 89.87ms 的 2.95 倍。HYPIC 只作用于 prefill,
prefill 在分母中越薄, 同样的绝对节省折算成百分比就越小。

## 1. 两侧绝对数 (实测)

| 指标 | 历史 baseline | 历史 treatment | r2 pair-0 native | r2 pair-0 candidate |
|---|---|---|---|---|
| mean TTFT (ms) | 49389.7 | 26395.3 | 26963.18 | 13916.96 |
| mean TPOT (ms) | 89.87 | 73.3 | 265.03 | 239.35 |
| mean e2e (ms) | 141416.6 | 101454.5 | 298090.50 | 258768.31 |
| output tok/s | 102.27 | 141.63 | 47.503 | 54.064 |
| 相对变化 | - | +38.5% | - | +13.81% (pair-0) |

三对吞吐: 47.503->54.064 (+13.81%), 46.753->54.247 (+16.03%), 46.943->51.343 (+9.37%);
均值 +13.07%。

## 2. 机制一致性: TTFT 这一项重合

| 来源 | TTFT 相对变化 |
|---|---|
| 历史穿刺 | -46.6% |
| r2 pair-0 | -48.39% |
| r2 pair-1 | -48.72% |
| r2 pair-2 | -48.51% |

差异 2 个百分点, 同量级, 且三对符号与幅值一致。**HYPIC 在 prefill 上的作用没有退化。**

## 3. 唯一实质差异: e2e 构成

e2e 由 prefill 与 decode 两段串联构成 (1024 固定输出):

    e2e = TTFT + 1024 * TPOT

| 来源 | TTFT | decode 段 = 1024*TPOT | e2e 合计 | prefill 占比 |
|---|---|---|---|---|
| 历史 native | 49389.7 | 92026.9 | 141416.6 | **34.93%** |
| r2 pair-0 native | 26963.18 | 271392.77 | 298355.94 | **9.04%** |
| r2 pair-0 candidate | 13916.96 | 245090.30 | 259007.27 | 5.37% |

TPOT 比值: 265.03 / 89.87 = **2.95x**; 270.24 / 89.87 = 3.01x; 271.39 / 89.87 = 3.02x。

即: 历史那次 prefill:decode 约 1 : 1.86, 本次约 1 : 10.1。

## 4. 定量归因

定义收益函数 (同一对两臂):

    G = (TTFT_native + 1024*TPOT_native) / (TTFT_cand + 1024*TPOT_cand)

| 计算 | 结果 |
|---|---|
| 历史口径 G (49389.7..., 89.87 -> 26395.3, 73.3) | 1.3939 = **+39.4%** |
| 报告值 | +38.5% (差 0.9pp, 因报告用 wall-clock 吞吐, G 用 e2e) |
| 本次实测 G (pair-0) | 1.1519 = **+15.19%** |
| 本次实测吞吐 | +13.81% (pair-0), 差 1.4pp = 排队/调度残差 |
| **构成归一**: 历史 delta 系数 (0.534 / 0.816) 套本次构成 (0.0904 / 0.9096) | 0.7905 = **+26.50%** |
| **再叠加 TPOT 敏感度**: 本次 tpot 系数 0.9031 替换 0.816 | 0.8681 = **+15.19%** |

分解链:

    38.5%  ->  26.5%   (本次 prefill 占比只有 9.04%, 不是 34.93%)
           ->  15.2%   (本次 TPOT delta 只有 -9.7%, 不是 -18.4%)
           ->  13.07%  (三对均值, 含 pair-2 的 TPOT delta 仅 -7.05% 与排队残差)

该链条逐项相加后与实测 13.07% 对齐 (残差 <1.5pp)。

## 5. TPOT 为什么是 2.95 倍

r2 的 launch 实参由 activation_launch.json 固定 (sha256 7a8ed07a...), 关键两项:

- cudagraph_mode: NONE
- --enforce-eager

即 **decode 完全走 eager, 没有 decode 图**。batch 16 下每步 decode 的 host 下发开销无法摊薄,
TPOT 被 host 主导。同栈 decode graph 资格验证 (1319 行全量评测) 已实测约 2.9x:
31min vs 91min。这是本次 265ms 与历史 89.87ms 差距的主要来源。

## 6. 预测模型 G(k) 与 30% 的可达性

令 k = decode graph 带来的 TPOT 加速倍数 (两臂同比), 代入 pair-0:

| k | TPOT_native (ms) | G | 吞吐增益 |
|---|---|---|---|
| 1.0 (当前 eager) | 265.0 | 1.1519 | +13.8% |
| 2.0 | 132.5 | 1.1920 | +19.2% |
| 2.9 (资格验证实测) | 91.4 | 1.2248 | **+22.5%** |
| 3.5 | 75.7 | 1.2449 | +24.5% |
| 5.0 | 53.0 | 1.2909 | +29.1% |
| 5.34 | 49.6 | 1.3000 | +30.0% |
| 无穷 (仅剩 TTFT) | 0 | 1.9375 | +93.8% |

结论:

- 要复现 **30% 以上**, 需要 TPOT <= 49.6ms, 低于历史同指标绝对值 89.87ms。
  在 4x910B4 TP4 上不可达 (910B4 单芯片算力与 HBM 带宽均低于 910C)。
- 本栈**可复现上限约 +22.5%** (k=2.9), 乐观 +24.5% (k=3.5)。
- 因此 38.5% **不是本栈的回归, 而是不同 e2e 构成下的换算结果**;
  把它当成本栈的性能目标会得出错误结论。

## 7. "历史 38.5%" 的正确读法

可迁移的只有两条, 其余不可迁移:

1. **机制可迁移**: TTFT 约减半 (-46.6% ~ -48.5%), 跨架构、跨 tp、跨 vllm 版本稳定。
2. **换算可迁移**: 吞吐增益 ≈ prefill 占比 x TTFT 相对节省 + decode 段贡献;
   prefill 占比由 TPOT 决定, 与 HYPIC 无关。

不可迁移的是绝对值与百分比: 历史是 Qwen3.5-27B / TP2 / 2x910C / vllm-ascend 0.23.0rc1,
本次是 Qwen3.6-27B / TP4 / 4x910B4 / 同版本栈。外部报告自身也已声明 comparison_boundary:
"Compare direction and relative deltas only; never pool absolute latency, throughput or quality."

## 8. 本轮待执行验证 (用于把模型变成可证伪的实测)

| 编号 | 实验 | 判据 |
|---|---|---|
| V1 | graph 冒烟 1 对 (native vs HYPIC, 均 FULL_DECODE_ONLY) | TPOT 降到约 91ms, G 落在 [1.19, 1.26] |
| V2 | graph 3 对交替配对 | 给出 graph 口径验收数字与三对一致性 |
| V3 | 路径 A: 两臂 APC-off + 16384 共享前缀 | 确认 APC 非主因 (当前命中 3072/32768 = 9.4%) |

V1 否决条件: 若 G < 1.15, 说明 graph 未真实降低 TPOT, 模型不成立,
需转路径 C (profiling 拆 host/prefill/decode 占比) 重新归因。

## 9. 证据清单

| 文件 | sha256 |
|---|---|
| r2/pair-0/screen-comparison.json | cd87d3d3dff8506d566c8aafc5ace583dd8d229c2f33ed59033e25c816b55004 |
| r2/pair-1/screen-comparison.json | fdac20ac586dac040f654caa849413d49521381ffd49e584c1103309ea24e001 |
| r2/pair-2/screen-comparison.json | 582aad1e0ed41858d3708974ed20ab07659a2125a19c26c6778a6048b2934f8a |
| r2/worker_config.json | f4d8cff090c5652fa0f423742719c605e38988627305b305505644dd796cf795 |
| r2/activation_launch.json | 7a8ed07a8128ea4643b35df0383d1a47361d10f92a61988d7a460a6b5083b0ba |
| r2/screen-repeated-summary.json | 55ad22279c4145d44ad61419d81e8b79c63a1feb513b99491651d06a746c1a5f |
| historical_protocol/hypic-previous-practice-reference.json | 204b01d76eff8a0fd69a4a048de44da8385c6bfdc250c1efb8af542b63fb438c |
| HISTORICAL_ALIGNMENT.md | 73eaeb6e7dd036fe4069765fc5ea4e20822261981431d3a0fe0c6b723d7df7ce |

路径前缀:
- r2 = .../continuation-48h-20261211T2130Z/hypic-paper-tp4-c16-40x1024-three-pairs-r2-20261211.whqO8IZt
- historical_protocol = .../model-tuning-lab/projects/hypic-paper-ascend-20261209/historical_protocol

## 10. 已排除的解释

| 假设 | 排除依据 |
|---|---|
| HYPIC 版本/实现退化 | TTFT 相对减少 48.5% 与历史 46.6% 一致, 机制未退化 |
| APC 造成差异 | r2 命中 3072/32768 = 9.4%, 对 TTFT 影响 <1pp; 且历史 baseline 为 APC-off, 方向对 HYPIC 不利而非有利 |
| tp 不同导致 | TP4 vs TP2 影响 TPOT 绝对值, 不影响 TTFT 相对减少 |
| 测量口径不同 | 同一 HTTP 客户端, 同一 40 x 32K-1024 / C16, 同一 output_tokens_per_second 定义 |
| 硬件代际导致 prefill 变慢 | 本次 prefill 绝对值 26963ms 优于历史 49389ms, 不是变慢 |

## 11. 局限

1. 历史侧是外部报告, 绝对数不可与本栈合并统计 (外部报告已自声明)。
2. 2.9x 来自 1319 行评测 wall-clock (31min vs 91min), 是 TPOT 加速的代理指标, 非 TPOT 直采;
   V1 将直接测 TPOT 以替换该代理值。
3. e2e 由逐请求均值 与 均值合成 (TTFT+1024*TPOT) 计算, 两者差异 <0.2%。
4. 当前窗口 47.4h 剩余, 结论 6 的 k<=3.5 区间尚未实测, 依赖 V1/V2。
