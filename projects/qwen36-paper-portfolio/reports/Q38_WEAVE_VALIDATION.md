# q38_weave 0.2.0 在 Qwen3.8-27B 上的端到端验证

> **2026-12-28 更新**　按用户最新的分档、分任务相对精度损失严格小于 1% 标准，0.2.0 同一 wheel 达标。详见[交付结论与限制](Q38_WEAVE_020_RELEASE.md)和[锁定版本安装说明](../plugin/q38_weave/INSTALL_020.md)。下面保留原零回退验收结论和原始计时。

> [0.2.1 串行全量与 0.2.2rc2 七个分片复核](../tools/tokenweave_20261218/PAPER310.md)已归档。两道逐题回退仍在。下文按原始版本保留，旧版速度不能直接赋给候选。

> [0.2.1 的 64K 三轮重算与 MMLU 接收试验](../tools/tokenweave_20261218/PAPER285.md)复现 82/82 条变化。同序原生逐 token 全等，自由调度未过。两种缩短接收时间的方案都未解决逐题分歧。

> [最新双档逐 token 检查和复验方法](../tools/tokenweave_20261218/PAPER270.md)使用独立 0.2.1 wheel。新客户端每档单轮对原生 32/32 全等，32K +9.94%，64K +15.86%。原生计算按插件组入批可复现两个 MMLU 分片全部 46 条差异。原协议结果保留，尚未通过完整无损验收。

> [0.2.1 的 64K 分片复核](../tools/tokenweave_20261218/PAPER264.md)覆盖旧版两个首行失分分片，完整输出一致从 619/768 增至 722/768。旧失分 2122、14735 恢复，新增 14719，仍未过无损。保留各版原始全量结论。

> [原生入批对照与四卡求和定位](../tools/tokenweave_20261218/PAPER262.md)复现了两道失分题的首次观测差异。改变线程优先级后两次原生仍有 22/90 条输出不同。保留自由调度和原判分结论。

> [0.2.1 的 64K 三轮正式配对和精度排查](../tools/tokenweave_20261218/PAPER254.md)已单列。新版该档吞吐中位 +15.06%，仍未满足完整无损标准。

> 后续[独立插件](../plugin/q38_weave/README.md)曾更新为 0.2.1 候选版。[新包验证记录](../tools/tokenweave_20261218/PAPER242.md)和[两档普通安装实测](../tools/tokenweave_20261218/PAPER248.md)单列。下文三轮计时、精度与复现命令始终对应 0.2.0。

**历史零回退口径（2026-12-27）**　当时两档性能通过，逐题零回退未通过。 2026 年 12 月 27 日复核，原生 MTP1 与统一版插件各启动 6 次服务。每档独立三轮 A/B 配对，吞吐增益中位数均达到 10%。两档 GSM8K 和 HumanEval 全量通过。全量 MMLU 仍有 7 次原对变未判。保留自由调度失败，[0.2.0 的最终验收](Q38_WEAVE_020_RELEASE.md)采用分档分任务相对精度损失 <1%，保留这些差异。

[安装说明](../plugin/q38_weave/INSTALL_020.md) · [源码](https://github.com/c1917797-bit/model-tuning-lab/tree/c4a9f52102facc1d0fc91fe451677f281dfe23d6/projects/qwen36-paper-portfolio/plugin/q38_weave/src/q38_weave/) · [wheel](../plugin/q38_weave/wheels/q38_weave-0.2.0-py3-none-any.whl) · [正式计时](../tools/tokenweave_20261218/PAPER206.md) · [复核入口](../tools/tokenweave_20261218/PAPER222.md) · [历史构建与中途结果](Q38_WEAVE_HISTORY_20261227.md)

## 1　验收范围

| 输入 | 吞吐提升 | TTFT 下降 | TPOT 下降 | E2E 下降 | 自由调度全序列一致 | 同序原生重算 |
|---|---:|---:|---:|---:|---:|---:|
| 32K | **11.57%** | 13.18% | 8.62% | 10.55% | 71/96 | 49,152/49,152 token |
| 64K | **15.50%** | 13.90% | 12.81% | 13.55% | 14/96 | 49,152/49,152 token |

每列改善取三轮配对变化的中位数。自由全等按 32 个请求 × 3 轮统计，每条 512 个输出 token 均相同才算全等。同序结果单列，不计入性能。

- yyp 的 4 张 910B4，物理 2–5 映射逻辑 0–3。Qwen3.8-27B BF16，TP4，Python 3.12.16，vLLM 0.30.0+empty，vLLM-Ascend 0.30.0，CANN 9.2.1。A 使用原安装版。B 只增加同一份独立插件。原生 MTP1、APC、FULL_DECODE_ONLY 保持开启。计时不启用 profiling 和诊断钩子。
- [tw_live.py](https://github.com/c1917797-bit/model-tuning-lab/blob/c4a9f52102facc1d0fc91fe451677f281dfe23d6/projects/qwen36-paper-portfolio/plugin/q38_weave/src/q38_weave/tw_live.py) 组织混合预填充投影、跨卡归约与相邻层重叠。[vtc22.py](https://github.com/c1917797-bit/model-tuning-lab/blob/c4a9f52102facc1d0fc91fe451677f281dfe23d6/projects/qwen36-paper-portfolio/plugin/q38_weave/src/q38_weave/vtc22.py) 在满足布局与依赖条件时将 GDN 两个原生分支直接写入合并结果。64K 另有 [pack38.py](https://github.com/c1917797-bit/model-tuning-lab/blob/c4a9f52102facc1d0fc91fe451677f281dfe23d6/projects/qwen36-paper-portfolio/plugin/q38_weave/src/q38_weave/pack38.py) 常驻布局与形状检查。收益属于整个组合，未拆分给单篇论文。
- **BS32 表示 32 条独立 HTTP 请求同时放行。** 两档在途峰值均为 32，引擎运行请求采样峰值分别为 32 和 11。32K 主测每轮 APC 命中 516,096 个 token，64K 为 0。所有轮次均无抢占。不能把 64K 解读为 32 条始终同时驻留，也不能把此结果外推到其他前缀分布。

## 2　正式性能明细

表中为原生 A → 插件 B，括号为改善幅度。时延取每轮 32 个主测请求的均值，单位为毫秒。每次服务先顺序执行两个同长度预热，再统一放行 32 条主测。共 12 次启动、24 条预热、384 条主测。32K 第二轮单轮低于 10%，按原协议完整保留。

| 输入 | 轮次 | 输出 token/s | TTFT（ms） | TPOT（ms） | E2E（ms） |
|---|---:|---:|---:|---:|---:|
| 32K | 1 | 133.590 → 149.200（11.69%） | 49564.902 → 43038.385（13.17%） | 132.669 → 121.121（8.70%） | 117358.983 → 104931.582（10.59%） |
| 32K | 2 | 133.136 → 146.236（9.84%） | 49616.152 → 43077.043（13.18%） | 132.983 → 122.613（7.80%） | 117570.627 → 105732.260（10.07%） |
| 32K | 3 | 132.227 → 147.525（11.57%） | 49594.690 → 43043.876（13.21%） | 133.885 → 122.337（8.62%） | 118009.994 → 105558.409（10.55%） |
| 64K | 1 | 37.793 → 43.650（15.50%） | 212486.776 → 182944.581（13.90%） | 212.684 → 183.504（13.72%） | 321168.679 → 276715.243（13.84%） |
| 64K | 2 | 37.796 → 43.697（15.61%） | 212953.941 → 183312.407（13.92%） | 210.756 → 183.748（12.81%） | 320650.240 → 277207.549（13.55%） |
| 64K | 3 | 37.788 → 43.539（15.22%） | 212777.651 → 183402.904（13.81%） | 208.784 → 184.308（11.72%） | 319466.359 → 277584.397（13.11%） |

- 输出吞吐为 16,384 除以统一放行到最后完整响应的墙钟秒数。吞吐增益为 B/A − 1。各时延改善为 1 − B/A。使用未舍入的原始时间判定。
- TTFT 从单条请求提交计至首个含输出 token 的 SSE 事件。TPOT 为最后与首个含 token 事件的接收时差除以 511。E2E 从单条提交计至响应结束，包含流式收尾。一次事件可带多个 token。
- 详见[原始分轮值、绝对差与逐轮复核](../tools/tokenweave_20261218/PAPER206.md)。混合预填充日志累计节省分别为 12.614–12.679 秒、56.926–58.601 秒。两侧调度和步数会变化，该分段只用于解释整模收益。

## 3　精度与逐 token 判定

精度沿用原题长，32K、64K 表示部署配置。关闭思考，贪心，正常 EOS，最多生成 2,048 个 token。损失为 A 减 B，相对损失以 A 正确数为分母。每项必须全量不降且无原对变错或未判，另需通过原数值、状态与长程判据。

| 任务 | 部署 | A 正确 | B 正确 | 损失百分点 | 相对损失 | 原对变错或未判 | 全序列 ID 相同 |
|---|---|---:|---:|---:|---:|---:|---:|
| [HumanEval](../tools/tokenweave_20261218/PAPER212.md) | 32K | 160/164 | 160/164 | 0 | 0% | 0 | 164/164 |
| HumanEval | 64K | 160/164 | 160/164 | 0 | 0% | 0 | 164/164 |
| [GSM8K](../tools/tokenweave_20261218/PAPER227.md) | 32K | 1,249/1,319 | 1,249/1,319 | 0 | 0% | 0 | 1,319/1,319 |
| GSM8K | 64K | 1,249/1,319 | 1,249/1,319 | 0 | 0% | 0 | 1,319/1,319 |
| [MMLU](../tools/tokenweave_20261218/PAPER211.md) | 32K | 1,139/14,042 | 1,136/14,042 | 0.02136 | 0.26339% | 5 | 13,534/14,042 |
| MMLU | 64K | 1,138/14,042 | 1,139/14,042 | −0.00712 | −0.08787% | 2 | 13,197/14,042 |

HumanEval、GSM8K 按单并发核对，未触发混合预填充。两档 GSM8K 各 486,489 个输出 token，HumanEval 各 42,138 个，原生与插件逐条相同。MMLU 每包最多 32 条提示。冻结首行规则仅能解析约 9.2% 的回答，上表不能代表模型真实答题水平。辅助末行正确为 32K 的 11,181 → 11,182、64K 的 11,178 → 11,187，保留其[直接错误、截断和未判明细](../tools/tokenweave_20261218/PAPER211.md)，不用于替换冻结结果。

**自由调度仍有分歧。** [32K](../tools/tokenweave_20261218/PAPER207.md) 与 [64K](../tools/tokenweave_20261218/PAPER208.md) 独立原生按插件的可观察入队顺序重算，64K 另对齐 KV 容量，98,304 个插件输出 token 均可重现。自由 A/B 仍有 107 个请求轮次不同。三次原生自身也有 13 和 29 个请求发生变化。该对照不能证明内部状态完全等价。原始数值核查见[32K](../tools/tokenweave_20261218/PAPER176.md)、[64K](../tools/tokenweave_20261218/PAPER181.md) 和[配对准入](../tools/tokenweave_20261218/PAPER202.md)。

[全量排批核查](../tools/tokenweave_20261218/PAPER220.md)发现 32K 有 29 个包、64K 有 40 个包出现输出差异，这些包在前两步已有可见的预填充差异。7 条冻结回退中，5 条所在包在第二步候选接收较少，1 条较多，另 1 条在首步较多。[额外诊断](../tools/tokenweave_20261218/PAPER215.md)在 32K 仍有 38 条不同，[同序原生重现了全部 38 条](../tools/tokenweave_20261218/PAPER217.md)。[输入队列观测](../tools/tokenweave_20261218/PAPER221.md)独立于正式版。

[两组入队观测和数值复核](../tools/tokenweave_20261218/PAPER225.md)显示，15 个包中有 14 个在第二次轮询结束前已取全，另 1 个包有 13 条晚到。仅延长等待不能恢复原始 A 的全部排批边界。[七次回退所在的完整分片](../tools/tokenweave_20261218/PAPER227.md)共 2,394 条回答，原自由排批有 296 条不同。同序数值复核均与 A 一致，覆盖 674,509 个输出 token。受控结果不替换上表自由评分。

[64K 第三轮独立对照](../tools/tokenweave_20261218/PAPER226.md)将入场次序与容量分开。原生服务保留 924 个缓存块，仅按插件观测次序放行，仍逐 token 重现插件 16,384 个输出 ID 以及与自由原生的全部 28 条分歧。该结论只适用于这轮受控诊断。

[补充的自由调度诊断](../tools/tokenweave_20261218/PAPER230.md)使用相同的客户端顺序写出 32 个独立请求。32K 两次原生与一次插件均为 32/32 条逐 token 全等，单对增益 10.52%。64K 两次原生仅 5/32 全等，按预案未启动插件。MMLU 的单请求多提示也未因原生引擎绑核而稳定。保留上述正式轮次与无损结论。

[MMLU 原生反向复核](../tools/tokenweave_20261218/PAPER232.md)在六个分片中重现全部 286 条 A/B 差异，2,304 条完整输出和 980,852 个 token 均与 B 一致。合并此前记录后，7 次首行回退均已双向验证。按 A 分组运行插件会重现 A，按 B 分组且对齐其 KV 容量运行原生也会重现 B。该结论未消除自由调度下的逐题回退。

[64K 传输与缓存复核](../tools/tokenweave_20261218/PAPER235.md)中，限制客户端发送缓冲后两次原生 32/32 全等，原生与插件 24/32。原生诊断仅将 KV 块数调到插件自然容量后与插件 32/32 全等。诊断不替换原生基线，不改变正式计时和精度原判。

[分阶段显存检查 S241](../tools/tokenweave_20261218/PAPER239.md)在额外诊断扩展下自然恢复 924 块。64K 与同传输的原生 A1 逐 token 全等 32/32，单轮吞吐 +14.50%，没有分配重试。诊断使用受限发送客户端，未计入上表和已发布 wheel。两档 MMLU 原判不变。

<a id="reproduce-020"></a>

## 4　复现方法

新环境可对两个独立冷启动的原生目录执行 `python3.11 -B tools/q38_weave_bench.py check-native A1目录 A2目录`。两轮分别指定 `--round 1`、`--round 2`。正式默认客户端保持不变。做附加传输诊断时，在 A1、A2、B1 使用相同的 `--transport bounded`，各用独立目录。

以下命令默认沿用正式计时的多线程客户端。另做自由调度诊断时，在两臂的 `run` 命令都追加 `--transport burst`，保留相邻的 `tools/tokenweave_20261218/burst230.py`。每次写入新目录。使用 `python3.11 -B tools/q38_weave_bench.py check-pair A目录 B目录` 比较同一档同轮的响应、首差和延迟。该命令不代替三轮验收。

在相同的获准环境中按 [安装说明](../plugin/q38_weave/INSTALL_020.md) 准备候选。基线进程使用未修改的安装版。原生插件名单按已验证的服务设置，启用候选时仅在其末尾增加 `q38_weave`。下列命令展示两档共用的服务参数。使用实际模型目录、已映射逻辑设备、空闲端口和原环境。先固定 `MODEL`、`PORT`、`LIMIT`、`ARM`。两次服务独立执行。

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
    # 仅复验时集中存放日志。普通安装可省去这两行。
    log_root="$(mktemp -d)"
    export Q38_WEAVE_DIR="$log_root/q38_weave" ;;
 *) exit 2 ;;
esac
python "$(command -v vllm)" serve "$MODEL" --host 127.0.0.1 --port "$PORT" --served-model-name qwen38-27b \
 --dtype bfloat16 --tensor-parallel-size 4 --seed 0 --max-model-len "$LIMIT" \
 --max-num-batched-tokens 8064 --max-num-seqs 32 --gpu-memory-utilization 0.94 \
 --no-async-scheduling --enable-chunked-prefill --enable-prefix-caching \
 --mamba-cache-mode align --enable-prompt-tokens-details --enable-logging-iteration-details \
 --mamba-ssm-cache-dtype float32 --kv-cache-dtype auto --language-model-only \
 --additional-config '{"enable_cpu_binding":false}' \
 --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":1}' \
 --compilation-config '{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2,4,8,16,24,32,48,64],"pass_config":{"enable_sp":false}}'
```

### 制品与环境核对

使用 Git 仓库时在 `releases/q38_weave/0.2.0` 目录核对 `sha256sum -c SHA256SUMS`。使用交付压缩包时在解压根目录执行同一命令。统一版 wheel 的 SHA-256 为 `044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f`。原机使用独立安装目录，B 通过 PYTHONPATH 指向该目录。使用干净虚拟环境时按安装说明安装同一 wheel，保持服务进程的 Python 与安装解释器一致。A 的插件名单不含 q38_weave。检查 B 的四个 worker 均加载正确版本和服务上限，核实 VTC、真实命中与回退日志。64K 另核对权重常驻记录。仅在独立的正确性诊断进程中，在上方 `case` 结束后、启动 B 的 Python 命令前，加入 `export Q38_WEAVE_MODE=verify`。该设置会增加计算，不能用于计时。

### 负载与对照

1. 使用相同部署、模型和分词器，保留相同的输入序列、前缀重叠、请求顺序、预热与进程冷启动条件。每轮重新启动两组服务。每档有两个预热输入和 32 个主测输入，各为 32,768 或 65,536 个 token。原始提示和输出只留原机。
2. 向本机服务的 `/v1/completions` 发送独立流式请求。每个请求的 `prompt` 为一条 token ID 数组，其他字段使用下方 JSON。两条预热串行完成，再让 32 个并发任务从同一屏障出发。必须逐条验证 HTTP 成功、SSE 完整结束、长度与 token ID，拒绝失败、提前结束或重试的轮次。[原始客户端调度](../tools/tokenweave_20261218/client160.py)依赖原机已绑定的输入与环境。
3. 下列 JSON 仅列性能请求的公共字段，提交前加入各自的 `prompt`。精度验证使用正常 EOS 和任务专用配置，需要单独生成精度请求。

```json
{
  "ignore_eos": true,
  "max_tokens": 512,
  "min_tokens": 512,
  "model": "qwen38-27b",
  "n": 1,
  "return_token_ids": true,
  "seed": 0,
  "stream": true,
  "stream_options": {
    "include_usage": true
  },
  "temperature": 0,
  "top_p": 1
}
```

[原机只读核查](../tools/tokenweave_20261218/PAPER222.md)逐一检查运行命令、wheel、所有请求文件、输出事件和三轮计时。没有原始输入时，可以使用自己的等长请求检验部署及增益。需另列 APC 命中、同时运行峰值与结果，不声称重放了相同输入或取得等价收益。

### 在自己的服务上复验

[独立客户端](../tools/q38_weave_bench.py)只依赖 Python 3.11 及以上的标准库，连接本机回环地址。它与 wheel 分开，适用于本报告的 OpenAI 兼容补全接口。客户端本身不会启动或停止模型。两档分别准备 UTF-8 JSONL 文件，前两行是预热，后 32 行是主测。每行是一条完整的整数 token ID 数组，32K 文件每行正好 32,768 个 ID，64K 为 65,536。使用模型配套分词器，保留真实前缀共享关系和请求顺序。原机的主测请求分别每条命中 16,128 和 0 个 APC token，改变这一分布会影响收益。

下面在仓库 `projects/qwen36-paper-portfolio` 或交付压缩包解压根目录下执行。服务每次冷启动后，在同机第二个终端设置当前服务对应的 `PORT`、`ARM`、`LIMIT`，并指定 `ROUND`（1 至 3）、本档固定的 `INPUTS` 文件和专用的 `RESULTS` 目录。每个服务只运行一次，先 A 后 B，逐轮分别存档。所有输入和响应留在获准的本机私有目录，不纳入 Git。端口须为仅供本次测试的本机服务。

```bash
set -euo pipefail
: "${ARM:?}" "${PORT:?}" "${LIMIT:?}" "${ROUND:?}" "${INPUTS:?}" "${RESULTS:?}"
case "$LIMIT" in 33280) N=32768 ;; 66048) N=65536 ;; *) exit 2 ;; esac
python3.11 -B tools/q38_weave_bench.py run \
  --length "$N" --arm "$ARM" --round "$ROUND" --port "$PORT" \
  --inputs "$INPUTS" --out "$RESULTS/$N/r$ROUND-$ARM"
```

每档 6 个目录都完成后再执行一次汇总。下例使用 Bash 展开文件名。

```bash
python3.11 -B tools/q38_weave_bench.py compare "$RESULTS/$N"/r{1,2,3}-{A,B}
```

汇总从流式原件复算，逐轮给出四项指标、绝对差 B−A、改善百分比、中位数及 32 条中完整输出 ID 相同的请求数。吞吐增大为正，时延减小为正。首个携带 ID 的事件计为首 token，TPOT 使用最后与首次携带 ID 的时间差除以 511。拒绝不完整流、复用响应、输入或缓存命中变化、缺少轮次、并发未重合。已有目录不会被覆盖。失败目录保留，排除原因后使用新目录。

客户端按本说明独立实现。已在两台机器使用本地模拟服务验证发包流程，并在 yyp 从全部 408 条历史 SSE 与原始时钟复算出相同指标，见 [S226](../tools/tokenweave_20261218/PAPER226.md)。原正式计时仍以 S206 的绑定客户端为准。独立复验输出 `formal=false`，还要另查模型和软件版本、插件实际加载、引擎驻留峰值、抢占与数值和精度回执。它不能自行证明这些条件。
