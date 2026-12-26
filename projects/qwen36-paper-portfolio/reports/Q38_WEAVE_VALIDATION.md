# q38_weave 在昇腾上的部署、性能与精度验证

[统一插件与安装说明](../plugin/q38_weave/) · [统一包注册检查](../tools/tokenweave_20261218/PAPER171.md) · [历史包溯源](../tools/tokenweave_20261218/PAPER166.md) · [历史计时核对](../tools/tokenweave_20261218/PAPER157.md) · [任务精度](../tools/tokenweave_20261218/PAPER164.md)

## 1　当前可以复现到哪一步

**2026-12-26 双档正式性能通过，精度尚未通过**　[12 份原始服务的三轮配对、逐轮绝对值与复核方法](../tools/tokenweave_20261218/PAPER206.md)。[统一版 wheel](../plugin/q38_weave/wheels/q38_weave-0.2.0-py3-none-any.whl) 两档共用，SHA-256 已与计时记录一致。原生 MTP1、APC、FULL_DECODE_ONLY 保持开启，BS32 同时放行，固定输出 512。下表均为配对改善比例的中位数。

| 输入 | 吞吐提升 | TTFT 下降 | TPOT 下降 | E2E 下降 | 自由全等请求数（每轮 32） |
|---|---:|---:|---:|---:|---|
| 32K | 11.57% | 13.18% | 8.62% | 10.55% | 21、27、23 |
| 64K | 15.50% | 13.90% | 12.81% | 13.55% | 6、4、4 |

两档引擎同时运行采样峰值分别为 32 和 11。[统一版 MMLU](../tools/tokenweave_20261218/PAPER209.md) 每档已复核 13,658/14,042 题。冻结首行有五条原对变未判。第 116、122 组的三项独立同序验证共 858 条，全部与原生逐 token 一致，保留自由调度失败。[32K](../tools/tokenweave_20261218/PAPER207.md) 和 [64K](../tools/tokenweave_20261218/PAPER208.md) 三轮独立原生复核在匹配可观察入队顺序、64K 同时对齐 KV 容量后，98,304 个插件输出 token 全部重现。自由 A/B 仍有 107 个请求轮次不同。下方为历史阶段记录。

**2026-12-26 32K 三轮正式吞吐通过**　[正式三轮与分歧复核](../tools/tokenweave_20261218/PAPER205.md)中，32K 吞吐增益中位数 11.57%，TTFT、TPOT、E2E 改善中位数分别为 13.18%、8.62%、10.55%。64K 已有两轮 +15.50%、+15.61%，仍需第三轮。MMLU 每档统一版已复核 12,288 题。第 9134 题和自由排批分歧仍未通过无损验收。

**2026-12-26 32K 第二轮**　[本轮独立复核](../tools/tokenweave_20261218/PAPER204.md)吞吐提升 9.84%，TTFT、TPOT、E2E 分别下降 13.18%、7.80%、10.07%。自由逐请求全等 27/32。前两轮分别高于和低于 10%，需第三轮判定中位数。

**2026-12-26 首轮正式结果**　[第一轮原始协议 A/B](../tools/tokenweave_20261218/PAPER203.md)在 32K、64K 的吞吐分别提升 11.69% 和 15.50%，两档各完成 1/3。自由逐请求全等分别为 21/32 和 6/32。统一版 MMLU 每档已复核 11,904 题，冻结第 9134 题拒绝仍在。尚无三轮中位数和无损结论。

**2026-12-26 计时接续**　[统一版正式配对及精度接续](../tools/tokenweave_20261218/PAPER202.md)已完成两档同调度重算与四秩数值检查复核，启动两档各三轮独立正式计时。第 107 组后统一版 MMLU 各 11,520/14,042 题。32K 冻结原对变未判 1 题，64K 暂未出现冻结原对变错或未判。正式中位数待六次计时分别封存。下表保留为历史诊断。

**2026-12-26 统一版实测更新**　[0.2.0 整模诊断与同序原生核对](../tools/tokenweave_20261218/PAPER201.md)使用同一份 wheel、原始 BS32 同时放行及固定输出 512。A 为已核对的历史原生记录，B 为本次独立 measure 实测。每档各一轮诊断，未计入三轮正式配对。

| 输入 | A → B 输出 token/s | 提升 | TTFT 下降 | TPOT 下降 | E2E 下降 | 自由 A/B 全等 | 受控 B/C 全等 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32K | 132.28 → 147.38 | 11.41% | 13.08% | 9.32% | 10.90% | 20/32 | 32/32 |
| 64K | 37.82 → 43.52 | 15.08% | 13.77% | 12.73% | 13.41% | 3/32 | 32/32 |

C 是单独控制输入顺序的原生重算，64K 另对齐 KV 池。C 不参加计时。第 101 组后每档统一版 MMLU 已配对 10,752 题，旧版另有 896 题，32K 第 9134 题仍拒绝。**尚不能签署无损交付。**

### 历史记录

2026-12-26 更新。[统一版双档 MMLU 复核](../tools/tokenweave_20261218/PAPER199.md)已覆盖各 10,368 题，32K 仍有一题原对变未判。原始自由调度无损尚未通过。旧版计时、统一版受控验证和正式配对分开报告。

2026-12-24，yyp。**0.2.0 用同一份 wheel 覆盖两档启动配置。** 两档均已在四卡完成 512 个输出 token 的长程数值验证和独立原生重算。受控原生重算逐条全等，自由调度有分歧。两个历史构建在目标负载上的整模输出吞吐单轮分别提升 10.55% 和 15.60%。尚无统一包的整模提速实测，三轮正式配对各 0/3。

| 版本 | 32K | 64K | 可以支持的结论 |
| --- | --- | --- | --- |
| 0.1 归档 | site32 | site64 | 对应两次历史实测，各自的插件文件与原机比对 |
| 0.2.0 | 同一个 q38_weave:register | 同一个 q38_weave:register | 同一 wheel 完成两档长程实机校验。受控原生输出重现范围见第 4 节 |

0.2.0 的 [tw_live.py](../plugin/q38_weave/src/q38_weave/tw_live.py) 组织混合批投影、跨卡归约及相邻层重叠。[vtc22.py](../plugin/q38_weave/src/q38_weave/vtc22.py) 复用原生 GDN 两个分支，满足布局和依赖检查时直接写出合并结果。64K 增加形状限制及 [pack38.py](../plugin/q38_weave/src/q38_weave/pack38.py) 的常驻权重布局。每个 worker 按服务上限选择一次。历史净收益属于整个组合，未分摊至单一算子或论文。

## 2　模型与基线

Qwen3.8-27B BF16，910B4 物理 2–5 映射进程内 0–3，TP4，Python 3.12.16，vLLM 0.30.0+empty、vLLM-Ascend 0.30.0，镜像 CANN 9.2.1。A 使用原安装版及原生 MTP1、APC、解码图。B 只增加插件。相同输入顺序、调度、内存、热身及生成参数，计时不启用 profiling 和数值探针。原生组与插件组各启动新进程。

## 3　历史输出吞吐和延迟

每档 BS32 同时放行，固定每请求输出 512。以 16,384 除以统一放行至最后响应完成的秒数。吞吐增益为 B/A−1，延迟下降为 1−B/A。下表均为一轮，延迟为请求均值。

| 负载 | 指标 | A 原生 | B 历史插件 | 改善 |
| --- | --- | ---: | ---: | ---: |
| 32K | 输出 token/s | 132.2829 | 146.2354 | +10.55% |
| 32K | TTFT 秒 | 49.615 | 43.155 | 降 13.02% |
| 32K | TPOT 毫秒 | 133.936 | 122.703 | 降 8.39% |
| 32K | E2E 秒 | 118.057 | 105.857 | 降 10.33% |
| 64K | 输出 token/s | 37.8175 | 43.7179 | +15.60% |
| 64K | TTFT 秒 | 213.128 | 183.066 | 降 14.10% |
| 64K | TPOT 毫秒 | 216.163 | 181.771 | 降 15.91% |
| 64K | E2E 秒 | 323.587 | 275.951 | 降 14.72% |

32K 达到 10% 增益只余约 0.558 秒，64K 余约 19.087 秒。原始计时分别见 [S26](../tools/tokenweave_20261218/PAPER26.md) 和 [S53](../tools/tokenweave_20261218/PAPER53.md)。每档三轮独立正式配对的提升中位数均达到 10% 且无损才可验收。不能以同一历史记录填满三轮。

## 4　准确性与边界

### 统一插件 0.2.0 的长程输出

A 是原生自由调度，B 是加载同一 wheel 的自由调度数值验证，C 是只用于诊断的原生重算。两档各 32 个主测请求，另有两次热身。下表计算 512 个输出 token 全部相同的请求数。首个差异后的所有 token 也都纳入比对。

| 部署 | A 与 B | A 与 C | B 与 C | B 与 C 全等 token | B 与 C 主测步形状相同 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [32K](../tools/tokenweave_20261218/PAPER179.md) | 24/32 | 24/32 | 32/32 | 16,384/16,384 | 329/329 |
| [64K](../tools/tokenweave_20261218/PAPER182.md) | 7/32 | 7/32 | 32/32 | 16,384/16,384 | 950/950 |

C 使用提示摘要调整入场顺序，未注入答案。32K 沿用自然缓存容量。64K 另把原生的 924 块调整到 B 实测的 892 块。A 与 B 的全部首差都能由原生计算在改变执行条件后重现。不能据此判定每个内部状态一致、自由调度无损或已有正式计时。详见 [32K 数值边界](../tools/tokenweave_20261218/PAPER176.md) 和 [64K 首差](../tools/tokenweave_20261218/PAPER181.md)。

### 两个历史构建 0.1 的任务结果

两档历史构建在 [GSM8K、HumanEval](../tools/tokenweave_20261218/PAPER164.md) 均完成全量。原题长度、关闭思考、单并发、贪心、正常 EOS、最大生成 2048。两档分别评测。

| 任务 | 每档 A | 每档 B | 损失百分点 / 相对损失 | 原对变错 | 每档逐项全等 token |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K | 1249/1319 | 1249/1319 | 0 / 0% | 0 | 486489 |
| HumanEval | 160/164 | 160/164 | 0 / 0% | 0 | 42138 |

这些单并发题没有触发混合预填充。MMLU 尚未完成，冻结首行评分有大量未解析，末行诊断不能代替冻结规则。[批量队列](../tools/tokenweave_20261218/PAPER170.md) 独立统计。两档历史同序检查分别见 [32K](../tools/tokenweave_20261218/PAPER152.md)、[64K](../tools/tokenweave_20261218/PAPER155.md)。旧版自由调度 32K 仅 22/32、64K 仅 5/32 请求的全部输出 ID 一致，故不能声明自由调度无损。

## 5　复现方法

在相同的获准环境中按 [安装说明](../plugin/q38_weave/README.md) 准备候选。基线进程使用未修改的安装版。原生插件名单按已验证的服务设置，启用候选时仅在其末尾增加 `q38_weave`。下列命令展示两档共用的服务参数。使用实际模型目录、已映射逻辑设备、空闲端口和原环境。先固定 `MODEL`、`PORT`、`LIMIT`、`ARM`。两次服务独立执行。

```bash
set -euo pipefail
: "${MODEL:?}" "${PORT:?}" "${LIMIT:?}" "${ARM:?}"
case "$LIMIT" in 33280|66048) ;; *) exit 2 ;; esac
export HCCL_DETERMINISTIC=true VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_PLUGINS=ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model
unset Q38_WEAVE_MODE Q38_WEAVE_DIR
case "$ARM" in
 A) ;;
 B) export VLLM_PLUGINS="$VLLM_PLUGINS,q38_weave"
    export Q38_WEAVE_DIR="$(mktemp -d)/q38_weave" ;;
 *) exit 2 ;;
esac
vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" --served-model-name qwen38-27b \
 --dtype bfloat16 --tensor-parallel-size 4 --seed 0 --max-model-len "$LIMIT" \
 --max-num-batched-tokens 8064 --max-num-seqs 32 --gpu-memory-utilization 0.94 \
 --no-async-scheduling --enable-chunked-prefill --enable-prefix-caching \
 --mamba-cache-mode align --enable-prompt-tokens-details --enable-logging-iteration-details \
 --mamba-ssm-cache-dtype float32 --kv-cache-dtype auto --language-model-only \
 --additional-config '{"enable_cpu_binding":false}' \
 --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":1}' \
 --compilation-config '{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2,4,8,16,24,32,48,64],"pass_config":{"enable_sp":false}}'
```

1. 先确认基线未加载候选，B 的四个 worker 都记录正确上限、PID、入口、VTC 绑定。检查真实混合批命中和回退。64K 另核对四秩权重记录。加载成功和实际接管需分开计数。
2. 在独立正确性进程中使用 `Q38_WEAVE_MODE=verify`。核对数值、状态、自由调度逐 token 和同调度原生逐项重算。任一关键项失败均保留首个分歧和回执。不要把校验耗时计入性能。
3. 在无探针的新进程按同一组冻结的两条热身和 32 条主测输入，各发独立流式请求同时放行。每条恰好 32,768 或 65,536 输入、512 输出，核对返回用量、终止及无重试。原始样本和逐帧响应留在原机。缺少原始输入时只能复现实验条件，不能宣称完全相同的记录。
4. 保留每轮原生和插件的输出 token 数、墙钟、TTFT、TPOT、E2E、服务退出和四秩记录。逐轮计算相对变化，再取三轮配对中位数。逐任务报告分数、绝对与相对损失和原对变错，原对变错必须为零。所有复验记录标注 wheel 摘要及测量协议。
