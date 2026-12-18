# Q32 混合预填充与原生 MTP1、APC 共存

本轮先筛选能替代真实计算的路径。Qwen3.8-27B BF16，vLLM 与 vLLM-Ascend 0.30.0，TP4，FP32 递推状态，APC align，MTP1，FULL_DECODE_ONLY。冻结 2 次预热和 32 条同时放行的 32768 输入、固定 512 输出。输入文件 SHA-256 为 `d822f49d6d28fd33dc73e0217e925518044a928a898277006b63a4ea68b3ab99`。计量每请求 APC 应命中 16128。各个 B 通过独立 general plugin 接入，不改已安装的推理栈。诊断不进入正式配对。

[复用原生 A 的证据](../q38_monthly_20261218/README.md) 为 `ppas-q32-A-probe02.zpMY6PPS`。无候选，墙钟 123.856 s，吞吐 132.283 token/s，平均 TTFT 49615.11 ms、TPOT 133.94 ms、E2E 118056.75 ms。70 个混合步共 87.719 s。按该轮估计，达到整模 +30% 需省 28.582 s，若全部来自混合步，每步需要省 408.3 ms。Q64 另用[原生容量测量](../../../sparse-prefix-ascend/APC_HEADROOM_030.md)，不可使用这份 Q32 预热、命中或速度外推。

## 本轮测量

### 只加计时的对照

`q38mix-time01.IvSuQ0Ju` 的 B 只围绕原生函数记流事件。第 2、8、17、26、35、44、53、62、69 个混合步，4 个秩、每步每秩 48 次 GDN、16 次注意力。按九步所有秩累积的事件区间除以前向事件区间。投影及输出通信在这两处核心调用之外。内层占比已包含在外层，不能重复计入。

| 原生调用 | 占采样前向 | 36 份占比的中位数 |
|---|---:|---:|
| GDN 核心 | 11.44% | 12.36% |
| 其中预填充适配 | 6.68% | 7.12% |
| 其中 FLA 内核调用 | 5.24% | 5.83% |
| Attention 前向 | 11.08% | 11.28% |
| 其中 FIA 路径 | 10.77% | 11.12% |

- 9 个采样步同几何的服务迭代耗时从 10.990 s 到 14.859 s。其余 61 步为 76.730 s 到 76.755 s。第 17 步第 3 秩 GDN 约 654 ms，其他秩约 153–155 ms。A 的 70 步中最大仅 1343 ms，计时 B 出现的 4 个超 1500 ms 步全部落在采样点。事件间隔含等待和排队，不能当作无插桩内核独占耗时，更不能由此断定硬件异常。
- 两条预热完全一致，计量仅 23/32 完全一致。9 条首差分布为第 136、184、280、424 个 token 各 2 条，第 352 个 1 条。探针未改任何数学计算。相同请求、计量 token 总数、缓存命中与总步数不足以证明自由调度逐项一致。保留差异，单列同输入逐位复核。

[服务顺序重建](../../../hypic-paper-ascend-20261209/validation/apc_mtp_coexist/analyze_schedule.py) 复核两臂各 329 步，B 的 36 份采样与推断出的行几何吻合。按首个输出包排序，仅 2/32 同位，496 对中 232 对翻转。9 处首差推断均在纯解码，均位于首个 SSE 包宽变化处。相同预填充切块的 7 条中仍有 2 条从第 280 个 token 分叉。SSE 无法单独确定草稿接受原因和每步物理行。

### Attention 与 GDN 联合数值检查

`q38mix-joint01.TtshGgjE` 的 34 个请求全部返回 512 个 token。两条预热完全一致，计量 23/32 完全一致，首差为 136、184、184、229、280、280、424、424、483。只有 1/32 的首 token 到达次序与 A 同位，8/9 处首差落在第一处 SSE 包宽改变的位置，9 处均推断在纯解码。自由调度仍未通过。162.879 s 含大量双算与同步，排除在性能判断之外。

- 混合步真实 KV 页宽 128。Attention 调用原生分页 TND FIA，并试用既有 `.out` 接口直接写入输出。另开缓冲区独立计算原生结果，按 BF16 位模式检查每个有效输出。四秩各 70 步 × 16 次，合计 4480 次。每秩 12,555,780,096 个 BF16 元素全等，且各步与服务日志一致。尚未证明直写能净省时间。
- GDN 对已有 head-first 存储直接按末维归一化，减少不必要的转置整理。预填充适配层两路各自生成状态，外层只回写一次。各秩含预热共 81 步 × 48 次，四秩共 15552 次。BF16 输出和 FP32 最终状态均逐位相同且有限，无回退。该结论不涵盖完整缓存复用或其他状态算子。
- 仅统计 70 个混合步。每秩每种调用顺序各 1680 对。以下为同帧事件累积毫秒在四秩的算术平均。各秩并行运行，不把四个秩的节省秒数相加。顺序交替绑定不同调用位置，需要单独报告两种顺序。

| 顺序 | 原生 ms | 候选 ms | 耗时减少 |
|---|---:|---:|---:|
| 原生先 | 3142.06 | 2840.26 | 9.61% |
| 候选先 | 3203.74 | 2858.90 | 10.76% |
| 合计 | 6345.81 | 5699.16 | 10.19% |

0.647 秒是带插桩的局部差值，与整模要求的 28.582 秒相差很大。下文另列不带重复计算的单插件结果。仅有此结果不值得启动正式三轮。

### HYPIC 的实际挂接点

`q38mix-coexist01.R2qZIRCj` 完成首条预热。第二条 HTTP 建立后收到错误 SSE，0 个 token，服务退出码见原始回执，作业退出码 1。四秩均完成初始化但未建立缓存，错误为 `missing layer-zero calls`。编译后模型的 `computation_graph.py` 在 558、562、576 行直接调用 `npu_gemma_rms_norm` 和两次 `unquantized_gemm`，Python 模块拦截没有覆盖。保留原生编译配置，改在命中的 FX 函数私有副本按层权重地址比对。

### HYPIC 与 GDN 的有序验证

用已经核实的原生 A 客户端首个非空事件推断提交次序。只有正确性诊断才在屏障后按该次序间隔 30 ms 发请求，客户端并发上限仍为 32。模型只接收冻结的请求，不接收 A 的输出。另查每条请求的提交、首个 token 的到达顺序、SSE 输出分组宽度、逐步批量和 512 个输出。即使各项全对，也只证明在这个到达条件下逐项相同。A 缺少完整每步槽位和草稿记录，不能签发全程同调度证明。有序运行禁止作为正式性能。原始屏障同时放行的结果必须另列。

**HYPIC 有序长程通过，适用范围仅限本次到达条件。** `q38mix-ordered01.1IoIKFBm` 加载了原始 0.30.0 和独立编译图诊断插件。沿用首层 16128–16383 的 256 行。四秩各 33 帧与真实权重地址、请求区间和部署哈希匹配。第 2 条预热用于建立缓存。仅候选整帧逐位等于独立原生重算时才使用候选，否则保留原生结果。

| 核对项 | 真机结果 |
|---|---|
| 热身、计量各自逐 token | 2/2、32/32 完全一致，计量 16384/16384 |
| 提交顺序、首个 token 顺序、输出分组宽度 | 均符合复核条件，A 和有序诊断逐步几何一致，共 329 步 |
| 实际采样 | 4 秩槽位与进度一致，第 0 秩采样摘要核对 17408 个 HTTP 输出，计量 8208 个草稿、接受 8115 个 |
| TP4 接管 | 32 条归一化和 QKVZ 投影各复用 8192 行。其中 30 条在有 MTP 草稿的混合步 |
| 小投影 `in_proj_ba` | 25 条全秩均通过，复用 6400 行。另 7 个秩与请求组合出现整帧位差，保留原生结果 |
| 整层跳过 | 0 层。没有把原生 APC 的命中量归给 HYPIC |

有序结果无法代表同时放行。BA 的紧凑投影不能直接替换。该工作负载上，8192 / (32 × 16640) = 1.54%，这仍只是首层少数操作的潜在省行比例。复核版含独立原生重算、采样摘要和拦截开销，不能直接交付为加速版本，也无法推出 30% 的整模增益。

### GDN 拆分和线性层计时

`q38mix-split01.tNvffoZf` 的 70 个混合步全部旁路。四秩日志的连续、交错、合并计数全为 0。卷积每步每秩各 48 次，线性层和通信 Python 钩子未命中。服务完成、计量 23/32 完全一致，不给任何收益。原生 `patch_qwen3_5.py` 把 `_forward_core` 函数复制给接收类，事后只改提供函数的类无法更新接收类。修复版在 `static_forward_context` 清点 48 个真实层，并在混合步逐层查 `no_compile_layers` 中的实例与实际调用。早期 `gdn_candidate.py` 的可选 split 借用旧绑定路径，本轮禁用。仅用默认 head-first 作为独立单插件候选。

### 真实接收类与计时失败

`q38mix-bound01.nryp1FRS` 在第 1 个混合步命中 48 层，随后插桩在第 2 步遇到 `triton_kernel_wrapper_functional` 没有 TorchDispatchMode 处理规则。作业失败。不能据此给出投影或通信耗时。后继 TokenWeave 改在私有的 FX 函数副本记录两处必要输入输出。另修复离线统计，把抽样次数、实际总调用数与样本耗时分开。旧版只有样本数的汇总不能还原全量占比。

### 分页 FIA v2

`q38mix-fiav201.EG0sweuO` 在 70 个混合步中每步轮换 1 个调用，四秩各检查 70 个样本、784736256 个 BF16 元素，均与 v1 逐位一致。首步不计时。四秩在原生先执行时，v2/v1 同帧耗时比的中位数为 0.9954–0.9975。候选先执行时为 1.0033–1.0059。效果随顺序反转，停止这一路径的全量验证。该轮始终返回 v1，跨服务计量 24/32 完全一致，不能归为 v2 输出差异。

### 单独启用 GDN head-first 的整模结果

`q38mix-gdnorder01.jIe38eL9` 有序复核通过。34 条请求逐 token 与 A 一致，分组宽度、首个 token 的到达次序、全部 329 个迭代的几何也一致。再以相同 GDN 插件做一次 BS32 同时放行，`q38mix-gdnclean01.cFI8kTJL`。安装栈和原生 A 配置保持不变，B 只加 `gdn_candidate`。插件副本、使用的布局函数和四秩第一次命中回执均通过核验。不启用事件、双算或逐帧跟踪，因此该轮不能单凭命中回执统计全部层。

| 指标 | 原生 A | 单插件 B | B − A | 改善 |
|---|---:|---:|---:|---:|
| 全部完成墙钟 s | 123.856 | 122.490 | −1.365 | 1.10% |
| 输出 token/s | 132.283 | 133.757 | +1.474 | 1.11% |
| TTFT ms | 49615.11 | 49213.76 | −401.35 | 0.81% |
| TPOT ms | 133.936 | 132.792 | −1.145 | 0.85% |
| E2E ms | 118056.75 | 117070.48 | −986.27 | 0.84% |

**仅单轮诊断，自由调度未过。** 两条预热完全一致，计量 21/32 完全一致。11 处首差均在首次包宽变化点，据日志推断均在纯解码。首 token 次序仅 3/32 同位。调整到达次序可以改变结论，不能单独归因于 GDN 或某一条草稿。两臂都达到在跑峰值 32、抢占 0、APC 命中 516096 / 1048576。两臂都为 70 个混合步，总耗时 87.719 → 86.896 s。纯解码也有 0.584 s 差异，插件只作用在预填充，不能把整轮波动全部算给算法。1.365 s 与 28.582 s 仍有很大距离。该路径不单独启动三轮或下游精度。

### HYPIC 在当前工作量上的可复用部分

[HYPIC §4.2–4.4](https://arxiv.org/html/2607.01299v3#S4.SS2) 面向可移位的片段复用。线性注意力合成片段转移和零初态的结果，全注意力还要处理拼接边界，未命中片段可以并行计算。当前的同位置首层复用只验证了局部操作，不包含上述完整机制。历史速度也不代表原生 APC 开启后的增量。

`q38mix-free01.VzrmUB8Y` 与有序诊断使用相同编译图插件，按原始 BS32 屏障同时放行。两条预热相同，计量仅 20/32 条逐 token 全等。归一化和 QKVZ 各复用 8192 行，BA 同样在第 0 秩 7 帧回退。四秩采样核对 17408 个 HTTP 输出，计量 8222 个草稿、接受 8102 个。用[到达次序复核](../../../hypic-paper-ascend-20261209/validation/apc_mtp_coexist/compare_arrivals.py)逐项对齐两个 B，12 处首差均在纯解码，槽位均变化，接受转拒绝和拒绝转接受各 5 处，另两处均是 bonus。A 没有完整槽位记录。这个对照定位了分歧阶段，不能确定根因，不宣布无损。

原机用[精确滑窗](../../../hypic-paper-ascend-20261209/validation/apc_mtp_coexist/segment_windows.py)扫描冻结 token。查询和供体均去除开头的共享段，排除自身，允许片段跨位置匹配。按查询行并集计数。任意其他请求列允许同时到达的请求互相供给，含双向重复，实际不一定有先完成的供体。结果只适用于前缀外相互之间的连续完全匹配。

| 负载 | 去掉的前缀 | 余下计量行 | 窗长 | 仅预热供给 | 含其他请求 |
|---|---:|---:|---:|---:|---:|
| Q32 | 16384 | 524288 | 16 | 489676 | 523776 |
| Q32 | 16384 | 524288 | ≥32 | 0 | 0 |
| Q64 | 19 | 2096544 | 256 | 65304（1 条） | 195370（3 条） |

Q32 的 16-token 匹配很多，不能据此推导更大片段可复用，也不能假设片段边界和递推状态免费。Q64 的 256-token 片段在仅预热和乐观口径下分别覆盖约 3.11% 和 9.32% 的剩余行。这里没有把行比例当成性能上界。暂停将该工作量上的大片段复用作为主要提速方案。保留自由调度反例和有序结果，不在未改变可证伪假设的情况下重跑。

## 按论文机制验证的两条路径

- [HA-NPU §6 布局规划](../ha_npu_20261218/)在能调用的四条路径中选型。37 个留出样本规划比固定布局慢 2.33%，停止扩展。
- [TokenWeave 的两段流水](../tokenweave_20261218/)先验证分片归约。两个真实混合步，按原切法全部失败。按本机归约区间重排后六种可整行选取的组合均逐位一致。分区保证逐位一致后，设备端串行仍多耗时 0.380–0.391 ms/次。下一步验证原文交错执行后的完整投影区间。

## 可恢复的阶段记录

在 yyp 使用共用 MAIN 入口与物理卡锁，按阶段释放。原机同名作业目录、启动标识、清理回执与审计文件为准。[实验台账](../../../../.agents/experiments/exp-20261218-mixed-apc-030.yaml)记录摘要和限制。AWMCP 作业号均省略前缀 `exec-000000000000`。超时先按原标签核对进程和回执，不能直接重投。

| 阶段 | 标签 | 运行与专项审计 | 结果 |
|---|---|---|---|
| mixed05 | q38mix-fiav201 | 0968 / 0969 | 两种顺序收益反向，停止 |
| mixed07 | q38mix-gdnorder01 | 096e | 单插件 GDN 有序 34/34 |
| mixed07 | q38mix-gdnclean01 | 096f | 同时放行计量 21/32，单轮诊断 |
| mixed09 | q38mix-free01 | 098f / 0991 | HYPIC 同时放行计量 20/32 |
| mixed08 | q38mix-bound01 | 0990 / 0992 | 计时插桩失败 |
| mixed10 | q38mix-ha01 | 09cc / 09d2 | 查询工作区失败，保留失败回执 |
| mixed11 | q38mix-tw01 | 09ce | 原生投影归约输入输出采集 |
| mixed11 | q38mix-twr01 | 09e5 | 12 个形状与连续切点组合均不等 |
| mixed12 | q38mix-ha02 | 09e6 / 09e7 / 09fa | 第 1 步拒绝全部 4 条 V 优先路径，按保留路径复核 |
| mixed11 | q38mix-twp01 | 09f9 | 保留归约区间，6 个组合逐位通过 |
| mixed11 | q38mix-twc01 | 0a09 | 同帧原生 TP4 通信及设备端重排成本 |

## 复核与复跑

yyp 原机执行根目录为 `/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-7d-20261217T090302Z`。下文 R 为此目录，D 为其下的 `hypic-c16-v030.ij5eJbRr`，HELPERS 为 `$D/pressure02`。目录名不代表本轮并发。先核对当前授权和根目录，重放只读留存，无须申请 NPU。每次新上卡必须另取输出目录与标签，沿用当前有效的 MAIN 调度和锁。不要把历史时钟、设备号映射或 PID 用作新授权。

| D 下入口目录 | 配置 | 额外源文件 |
|---|---|---|
| mixed01 | timing.json | mixed_time.py |
| mixed02 | coexist.json | [q38_apc_mtp.py、audit.py](../../../hypic-paper-ascend-20261209/validation/apc_mtp_coexist/) |
| mixed03 | joint.json | [attention_prefill.py、audit_attention_prefill.py](../attention_prefill_20261218/) 和 [gdn_prefill_probe.py、audit.py](../gdn_prefill_20261218/) |
| mixed04 | split.json | mixed_linear_time.py、[gdn_split_probe.py、audit_split.py](../gdn_prefill_20261218/) |
| mixed05 | fia_v2_sample.json | [FIA v2 同帧试验](../attention_prefill_20261218/FIA_V2.md)的插件和审计器 |
| mixed06 | ordered.json | mixed02 文件、q38_compiled.py、ordered_client.py、q38_sample.py、analyze_schedule.py 及各自的审计器 |
| mixed07 | gdn_ordered.json 或 gdn_clean.json | gdn_candidate.py、gdn_prefill_probe.py、audit_candidate.py、ordered_client.py |
| mixed08 | bound.json | mixed_fx_time.py、gdn_split_bound.py、gdn_split_probe.py、audit_split.py、audit_bound.py |
| mixed09 | free.json | 与 mixed06 相同，不启用有序客户端 |
| mixed10、mixed12 | layout.json | 见 [HA-NPU 试验](../ha_npu_20261218/) |
| mixed11 | tw_capture.json | 见 [TokenWeave 采集与独立回放](../tokenweave_20261218/) |

在相应入口目录，P 为上表配置文件，B 为 R 下具体作业目录。证据核对要使用当轮入口。前三个目录的 mp_run.py SHA-256 为 `0f88eb9357d7dd000a8bac971d9a52a704bb96456228f2d5a2f902f857ccb756`。mixed04 增加 GDN_SPLIT_ 环境变量白名单，入口 SHA-256 为 `d7c463bc700081ca06b2180671fe37842f3e6100ab21496db0ad86bd09a5c391`。mixed05 起入口哈希为 `72a7e1d54dc00076aa1e3f2f1a02c0ee5e19c804942367c532de3c10165ccfca`，支持另列有序正确性诊断。入口按哈希依赖[原生传输与审计脚本](../q38_monthly_20261218/)，同时核对命令、环境、插件副本、HTTP 和 SSE 回执、并发屏障、图捕获以及清理状态。返回 2 时区分输出了完整 JSON 的长程差异与运行异常。

```bash
(cd "$B" && sha256sum --quiet -c SHA256SUMS)
# 完成后生成全量文件清单的作业另查 evidence，启动失败的记录只有调度回执
list="$PWD/$(basename "$B").evidence"
(cd "$B" && sha256sum --quiet -c "$list")
```

按各入口目录中实际留存的文件重建核验，原请求、输出、真帧及服务日志仅留原机。

```bash
python3 -B audit_mix.py "$HELPERS" "$P" "$B"
# mixed01。mixed04 缺少投影计数，汇总应拒绝
python3 -B summarize.py "$AUDIT_JSON"
# mixed02 或 mixed06
python3 -B audit.py --trace "$B/candidate/q38_apc_mtp" --client "$B/candidate/client" \
  --inputs "$(dirname "$R")/qwen38-c32-frozen-tokens.json" \
  --reference "$R/ppas-q32-A-probe02.zpMY6PPS/native/client"
# mixed03
python3 -B audit_attention_prefill.py "$B/candidate/q38_attention_prefill" verify --server "$B/candidate"
python3 -B audit.py "$B/candidate/gdn_prefill_probe" --mode verify
# mixed04
python3 -B audit_split.py "$B/candidate/gdn_split_probe" --mode verify --engine-log "$B/candidate/server.stdout"
# mixed05
python3 -B audit_fia_v2.py "$B/candidate"
# mixed06
python3 -B audit_sample.py "$B/candidate"
python3 -B "$D/mixedReview01/audit_fx.py" "$B/candidate"
# mixed07
python3 -B "$D/mixedReview01/audit_candidate.py" "$B/candidate" "$AUDIT_JSON"
# mixed08
python3 -B audit_bound.py "$B/candidate/gdn_split_bound" --mode verify --engine-log "$B/candidate/server.stdout"
# 有序和自由调度的采样差异与片段可用性，使用 mixedReview01 原机脚本
PYTHONPATH="$D/mixed09" python3 -B "$D/mixedReview01/compare_arrivals.py" \
  "$R"/ppas-q32-A-probe02.zpMY6PPS/native "$R"/q38mix-ordered01.*/candidate "$R"/q38mix-free01.*/candidate
python3 -IB "$D/mixedReview01/segment_windows.py" \
  "$R"/ppas-q32-A-probe02.zpMY6PPS/native "$R"/q64cap-A-natural02.yGux2Bo8/native
```

新实验把本目录的 mp_run.py、audit_mix.py、选定配置和对应源文件放入新的隔离目录。先验证 SHA、输入、软件栈以及共享调度入口。在该目录执行一次无设备计划检查。仅在目标机与物理 2–5 映射、授权和资源复核通过后运行实际入口。这里 ADMIT、CONFIG、TAG 为当前调度入口、有效租约配置和唯一标签。命令中 0–3 为该容器内逻辑序号。每阶段退出后释放锁，再做离线审计。

```bash
python3 -B mp_run.py plan "$HELPERS" "$P"
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python3 -B "$ADMIT" --config "$CONFIG" --wait-seconds 1200 \
  tp4 "$TAG" -- timeout -k 90s 1800s python3 -B "$PWD/mp_run.py" run "$HELPERS" "$PWD/$P"
```
