# 原生 APC 之后，稀疏前缀还能省多少

**历史 Q32 上不建议为 16K 检查点单独启动三轮测速。** 放宽到所有请求都能命中，新增复用至多占剩余预填充行的 1.54%。已核对 Q32 原生回执并在 yyp 冻结自然 Q64 输入。下文将复用上界与单轮容量实测分列。

## Q32 的历史上界

[冻结输入摘要](../../.agents/experiments/exp-20261217-hypic-v030-mtp1.yaml)记录 2 条预热、32 条计量的共同前缀为 16,390。输入文件 SHA-256 为 `d822f49d6d28fd33dc73e0217e925518044a928a898277006b63a4ea68b3ab99`。[原生诊断](../hypic-paper-ascend-20261209/reports/HYPIC_BS32_ORDER_AND_BUDGET.md)为 Qwen3.8-27B、0.30、MTP1、同步 eager、8,064 行预算、每请求 32,768 输入与 512 输出。[逐请求复核](../hypic-paper-ascend-20261209/validation/audit_hypic_34.py)要求每条计量请求原生 APC 跳过 16,128 行，联合对齐粒度为 896。这些历史数据不能代替[本月两档部署基线](../../.agents/INFERENCE_GOAL.md)。

| 按 32 条计量请求计算 | 保留原生 APC | 假设已备好 16,384 检查点 |
|---|---:|---:|
| 仍需预填充的输入行 | 532,480 | 524,288 |
| 全注意力因果位置对，每头每层 | 13,018,337,280 | 12,885,164,032 |
| 各请求独享整块预算时的分块数之和 | 96 | 96 |

16,384 已达到[当前槽位的长度上限](../hypic-paper-ascend-20261209/monkeypatch/hypic-prefix/hypic_prefix/boundary.py)。即使存在更长的成对前缀也不会增加本实现的上界。一次命中最多新增 256 行。因果位置对按每条从首个未命中位置到输入末尾的可见键数求和，最多减少 1.023%。按完整的 8,064 块从零切分且保留 896 与 128 对齐，只能落在 8,064 或 16,128，新增为零。实际混批可能提前切分，表中分块数不能当作引擎步数。

建档若从 APC 的 16,128 处强制再切 256 行，该条请求的理想分块数由 3 增至 4。每秩按完整快照复制一次需写入 256 MiB 注意力 KV，32 次恢复的写入量合计 8 GiB。若能保留原生共享页、仅另存尾段，对应为 4 MiB 和 128 MiB。二者均未计递推和卷积状态、源读取、首读校验、同步和额外元数据。当前插件要求 MTP、APC 关闭，恢复目标页互不重叠。尾段方案需要独立验证共享页所有权和续算状态，尚未实现。

## 原机输入与回执复核

在 yyp 的 `continuation-7d-20261217T090302Z` 下，以 `hypic-c16-v030.ij5eJbRr` 为 D。原始请求、题目和输出均留原机。

- 对 `hypic-v030-native-c32.nRyY1PyH/native/client` 原始回执重算。32/32 条计量请求原生 APC 均为 16128。对每条取两条预热中最长的公共前缀，24 条为 16390、8 条为 16391。再放宽到任一同批来源时，32 条均为 16391。上述额外 8192 行是计算上界。D 内 `natural01/apc-check01.json` 的 SHA-256 为 `f3b1ac0299de2a3f1e93e440ce685253855d0e9616274acc4acf91ed60a18b3b`。
- 此前未找到 Q64 冻结包。本次选用原机 LongBench v2 的自然长文作为单独的性能负载，保留完整问题和选项。按数据原顺序检查 54 条，18 条不够长，2 条未在有限搜索内找到精确裁切点。取最先符合要求的 34 条，前 2 条预热，后 32 条计量。仅裁正文尾部并对整条重新分词，不填充、不按重叠筛选。该集合不用于打分。
- 32 条不同的 65536 输入，全体公共前缀 19。与两条预热的最长匹配为 19 到 22。仅有一对同批请求相互匹配 65052。即使任意到达顺序都可复用，按 896 对齐全批最多去重 64512 行，占 2097152 输入的 3.08%。按当前 16K 插件上限即使这对请求也只能多用一个 16K 前缀。随后实测原生 APC 命中为 0，见下节。该组与历史 Q32 的语料结构不同，只比较各自相同输入的 A/B。
- D 内 `natural-q64.QArrOr70/private` 的 `frozen.json` SHA-256 为 `ac61bd44c17e9420c642ed16891edf8714b2184bc4db9a623c48cbf79b0e9ea6`，`selection.json` 为 `4b1abe8a93e8ce7e3a686a03a8e9ebb1c415235052126f4101801779f03d69a7`，`summary.json` 为 `8e360efb4b676449cb7182895e58d38103c70ce3c24454e8413d62a9fd6a0dd9`。复核可用下列命令，使用 tokenizers 0.22.2 和全新目录。

```bash
umask 077
out=$(mktemp -d "$D/q64-recheck.XXXXXXXX")
TOKENIZERS_PARALLELISM=false "$RUNTIME/exact-image-python" -B tools/natural_q64.py \
  --data "$D/quality38/data.json" --tokenizer "$D/quality38/model/tokenizer.json" \
  --output "$out/private"
sha256sum "$out"/private/*.json
```

## Q64 的必要容量条件

本地 [QuALITY 回放](ALIGNED_030.md) 的 2,086 条输入全部短于 16,384，未拼接或填充为 Q64。没有沿用 Q32 的 APC 命中值。只按[模型配置](../../.agents/INFERENCE_GOAL.md)估算，单卡 32 GiB 减去 55,562,855,904 字节权重的四分之一，最多容纳 1,249,330 行注意力 KV，每行每秩 16 KiB。忽略其余开销，按 65,536 输入加 512 输出做全长预算。

- 32 路全部同时驻留要物理去重至少 864,206 行。若仅一个公共段供 32 条共享，需至少 27,878 行。128 对齐需 27,904 行，若仍按历史 896 对齐则需 28,672 行。
- 无共享时理想最多驻留 18 条。假设只有一份 16,384 的共享段，最多 24 条，32 条需要约 37.44 GiB/卡。独立克隆每请求 KV 无法取得这种物理共享。

上述是容量条件。32 路同时放行允许排队，实际驻留、抢占、重算和额外内存要在真实服务中测量。

## 原生 Q64 容量诊断的入口

先在已授权的原机设置 R、D 和仓库路径。下例使用[同一套 Q32 服务辅助函数](../qwen36-paper-portfolio/tools/q38_monthly_20261218/run_arm.py)，测量前需审查当前窗口和设备。仅在独立 Q64 诊断进程把已核哈希的发送器和回执读取器的 INPUT 从 32768 设为 65536，原文件不变。服务上下文设为 66048，保留原生 MTP1、APC、FULL_DECODE_ONLY 解码图和 8064 预算。先核对 2 条预热，再按 32 路同时放行，检查实际并发、每步上下文行、队列峰值、抢占、重算和退出。监控采样只代表观测下界。此处无候选，不能作为吞吐增益。

```bash
set -euC
H="$REPO/projects/qwen36-paper-portfolio/tools/q38_monthly_20261218"
T="$REPO/projects/sparse-prefix-ascend/tools/capacity_q64.py"
F="$D/natural-q64.QArrOr70/private/frozen.json"
args=(--helpers "$H" --frozen "$F")
python3 -B "$T" plan "${args[@]}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
tag=q64cap-A-$(date -u +%Y%m%dT%H%M%SZ)-$$
admit="$REPO/.agents/workstreams/qwen36-damp-ascend-20261006/yyp-device-admission/main_admit.py"
python3 -B "$admit" --config "$R/YYP_LEASE_CONFIG.json" --wait-seconds 1200 tp4 "$tag" -- \
    timeout -k 90s 1800s python3 -B "$T" A "${args[@]}"
python3 -B "$T" audit "${args[@]}" --owner "$R/$tag."*
```

## Q64 原机实测 · 2026-12-18

yyp 2–5 卡，Qwen3.8-27B BF16，vLLM 与 vLLM-Ascend 0.30.0，TP4，原生 MTP1 与 APC，同步调度，FULL_DECODE_ONLY。已看到图模式和捕获日志。2 条预热、32 条计量，每条 65536 输入、512 输出，全部 34 条完整返回。BS32 指用户侧同时放行，HTTP 重叠峰值确为 32，首末提交跨度 3.393 ms。**本轮为原生容量和性能诊断，没有候选对照或增益结论。**

| 指标 | 原生实测 |
|---|---:|
| 输出吞吐 | 37.817 token/s |
| 平均 TTFT | 213127.69 ms |
| 平均 TPOT | 216.16 ms |
| 平均 E2E | 323586.90 ms |
| 屏障放行至最后完成 | 433.239 s |
| 引擎 KV 容量 | 735281 token |
| 运行与等待峰值，分别采样 | 11、31 |
| KV 使用率采样峰值 | 95.67% |
| 抢占计数增量 | 0 |

430 次监控采样均成功。实际最大生成宽度为 11，未观察到 32 路同时纯解码。APC 命中 0/2097152，计量上下文行正好 2097152。重算独立计数器缺失，不用 0 替代。按 [step_cost.py](../qwen36-paper-portfolio/tools/q38_monthly_20261218/step_cost.py) 从迭代日志复算，纯预填充 10 步 13.179 秒，混合批 297 步 363.740 秒，纯解码 631 步 45.015 秒，其他 11.305 秒。按此单轮 A 估算，吞吐提升 30% 需至少 49.163 token/s，墙钟至多 333.261 秒，需节省 99.978 秒。即使移除全部纯解码时间也不够。优先找能降低混合批计算或内存成本的路径。

第一次 `q64cap-A-natural01.bxYrTBsb` 在预热收到 HTTP 200 后因 SSE 首行长度上限而拒绝，正常释放。客户端仅在 Q64 独立进程将每行上限由 256 KiB 改为 1 MiB，保留 8 MiB 流上限、原始采样与所有验证项。重试实测首条预热第一行 292044 字节，超过原 262144，34 条第一行范围为 244428 至 306569 字节。没有缩短或删改请求。

有效 R 目录为 `q64cap-A-natural02.yGux2Bo8`，清理与证据清单校验通过。D/pressure02 内的全文件清单 SHA-256 为 `b781155b784eeb699f7558ce258375b29c63e65bcc787842f5b091c44d51bc6f`，`capacity_checked.json` 为 `2c22ea7ca96052ceac82d92adbadb77d8f1c59fd0f06651127aa5fda7bdb6a7b`，`stepcost64.json` 为 `5f21725126fb0953f6c71af0265ce6fed1a31aa705e22185f50d0df90a0acf6f`。离线重算与原件字节一致。按上节环境执行 `python3 -B "$H/step_cost.py" "$D/pressure02/capacity_checked.json" "$R/q64cap-A-natural02.yGux2Bo8"` 可复核分段。

## 复核

在项目目录运行。第一条仅检查仓库摘要和算术。最后一条留给已获准读取真实原生回执的环境，使用相应输入档的原生客户端目录。脚本只打印汇总，不输出原始 token。

```bash
python3 -B tools/apc_headroom.py history
python3 -B tools/test_apc_headroom.py
python3 -B tools/apc_headroom.py trace "$FROZEN" "$NATIVE_CLIENT" \
  --sha256 "$FROZEN_SHA256" --budget "$MAX_BATCHED_TOKENS" --native-page "$APC_ALIGNMENT"
```

`trace` 读取冻结 JSON 的 `warmup` 和 `requests`，并按请求体摘要、原始 SSE、响应 ID 和 usage 绑定 `client/request-00` 至 `request-31` 的回执。仅对已确认原生、无额外历史来源的服务使用。分别报告预热来源上界和允许未来同批请求作来源的宽松上界，均逐条扣减实际 APC，忽略驱逐与发布时间。另按计量请求的字典序相邻最长共同前缀累计理想共享页，重复 k 次的页仅去重 k−1 次。正式计时仍需独立核验服务参数、预热、实际发车与每秩状态。
