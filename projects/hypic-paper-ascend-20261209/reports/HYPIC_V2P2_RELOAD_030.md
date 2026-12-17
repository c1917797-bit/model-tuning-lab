# HYPIC v2p2 在 vLLM-Ascend 0.30 上的独立插件复验

2026-12-17 · yyp 物理 2–5 · [插件源码](../monkeypatch/hypic-ascend/) · [原版 v2p2](../monkeypatch/v2p2/) · [历史 +38.04% 复核](HYPIC_V2P2_VALIDATION.md)

**加载和整段复用通过，输出一致性失败。** 直接使用既有 `hypic_ascend-0.3.0.dev5` wheel 的 `v2p2` 模式，无算法改写。原生 A 和插件 B 各启动一次。两条 32K/512 计量请求均命中，四秩各覆盖 48 个 GDN 层及 16 个全注意力层。每条保留 8 个边界 token，实际跳过 16,376 行。计量请求完整输出匹配 0/2，两个预热响应匹配 2/2。

本轮为独立服务单流诊断。可确认平均首 token 快了 2.238 秒。后续生成抵消了时间节省。两条样本不能确立稳定的吞吐退化。没有取得无损 +38.04% 的证据。保持门槛，未启动正式 BS32 三轮，未进入任务精度评测。原生 A 已封存，条件不变时直接复用。

## 直接回答本次复验

| 指标 | 干净原生 A | 只加 HYPIC 的 B | 相对变化 |
|---|---:|---:|---:|
| 输出吞吐，tok/s | 8.8311 | 8.8087 | −0.25% |
| 平均 TTFT，秒 | 4.9460 | 2.7080 | −45.25% |
| 平均 TPOT，毫秒 | 103.7705 | 108.4406 | +4.50% |
| 平均 E2E，秒 | 57.9732 | 58.1217 | +0.26% |

| 清单索引与起点 | TTFT 毫秒，A → B | TPOT 毫秒，A → B | E2E 秒，A → B | 首差，从 1 起 | 不同位置 / 512 |
|---|---:|---:|---:|---:|---:|
| 1，3264 | 4952.30 → 2745.75 | 105.853 → 108.904 | 59.044 → 58.396 | 22 | 419 |
| 40，5760 | 4939.61 → 2670.35 | 101.688 → 107.977 | 56.903 → 57.847 | 21 | 488 |

正文预热 E2E 为 2.886 → 3.805 秒，前缀预热为 0.671 → 0.677 秒。两组计量请求的原生 APC 都已命中 2,688 行。其余 30,080 行中，B 的整段复用比例为 54.44%。同一行跨四秩只计一次。首差后的输出受不同上下文影响，不能把位置差异比例解释为任务精度损失。

## 为什么首字加速没有转化成吞吐提升

冻结 512 输出，每条平均 TTFT 节省 2.238 秒，TPOT 每个间隔增加 4.670 毫秒，511 个间隔合计增加约 2.386 秒。两项相抵，平均 E2E 增加约 0.149 秒。下表从原生日志逐步求和，未将服务端时间与客户端时间相加。

| 索引 | 预填充秒 A → B | 解码调度步 A → B | 解码秒 A → B | 解码每步均值毫秒 A → B |
|---|---:|---:|---:|---:|
| 1 | 4.808 → 2.603 | 259 → 261 | 53.831 → 55.233 | 207.84 → 211.62 |
| 40 | 4.789 → 2.515 | 263 → 260 | 51.538 → 54.891 | 195.96 → 211.12 |

两条合计含预填充耗时少 4.479 秒，解码多 4.756 秒。解码总步数 522 → 521，增量主要来自平均步耗时。输出内容有变化，服务间存在系统负载和时间顺序的影响，不能据此把差值归因于某个算子或草稿接受率。若当前串行解码耗时完全不变，即使将整个首 token 阶段缩短到零，理论吞吐改善也只有约 9.33%。此估算不适用于并发调度。

旧版使用 40 条、并发上限 16、1024 输出的异步服务和原生解码图。压缩某条请求的预填充还可能减少同批其他请求等待解码的时间。旧版同步对照也有 +35.13%，不能把全部差距归结于异步。模型、MTP、图模式、并发、长度和服务隔离同时发生变化，本轮不能单独分解各因素的影响。两个百分比无法按版本直接相减。

## 复用的是哪一份代码

从 yyp 的历史异步目录 `hypic-paper-worker-multicache-graphs-v2p2-async-20261216.q03S8iKD` 读取 GDN、全注意力、批处理三个源文件，其 SHA-256 分别与 Git 归档完全相同。再和本轮实际加载的 dev5 安装目录对照。共找到 39 个同名函数和方法，其中 22 个抽象语法树一致、17 个有差别，新版另加 3 个。统计包括文档字符串与异常消息，不能把函数数量解释为算法变更比例。输入数据、调用的后端和计算顺序仍会影响结果。

- [原版状态组合](../monkeypatch/v2p2/vllm_hypic_gdn.py#L323) 与 [0.30 实现](../monkeypatch/hypic-ascend/hypic_ascend/core/gdn.py#L358) 均使用 `start_right = capsule.transition @ left_state + capsule.zero_end`。构建片段缓存的 `build_gdn_capsule` 以及捕获注意力正文的 `capture_attention_body` 函数语法树一致。两处正文都保留 8 行接缝。
- [旧版入口](../monkeypatch/v2p2/vllm_hypic_plugin.py#L182) 明确拒绝启用投机解码。旧图路径曾依赖[当时 runner 的条件修改](../archive/v2p2/runner-023.diff)。直接把旧入口放到 MTP1 环境会触发契约检查。旧版 +38.04% 也无法证明插件在干净的 0.30 安装上有相同净收益。
- [已有适配层](../monkeypatch/hypic-ascend/hypic_ascend/adapters/v030.py) 处理原生草稿槽、保留槽、卷积历史行、缓存布局和写入通知。当前适配只在纯预填充且完整片段及后续至少一行都能落入同一调度块时复用。混合调度和原生 MTP 解码回退。
- [前次第 22 个 token 定位](HYPIC_MONKEYPATCH_DEV5.md) 已观察到第 0 层接缝输出差异。本轮清单 1 重新出现相同首差位置。本次没有逐层双算，不能从首差位置断言每次都是同一数值原因。原论文也讨论了原始隐藏状态在独立预填充后可能发生偏移，见[论文第 6.3 节](https://arxiv.org/html/2607.01299v3)。原论文的任务分数与本项目逐 token 约束分别判断。

## 为什么不能把结果外推到冻结 BS32

[精确窗口枚举](../validation/audit_hypic_opportunity.py) 在原机对 2 条预热和 32 条计量输入双向扫描。每条计量请求的查询窗口只与其他请求逐字节比较，允许来源在原生缓存区内、来自预热或甚至尚未实际到达。计量时只统计 APC 后未消除的行并集，未扣除边界、调度块和缓存构建成本。该计算提供乐观的覆盖上界。

- 逻辑公共前缀为 16,384，逐 ID 实际公共前缀有 16,390。APC 已覆盖 16,128，32 条合计尚需处理 532,480 行。
- 连续长度至少 64 的不同位置匹配可覆盖 8,192 行，约 1.54%，全部在公共前缀内。长度至少为 16K 的跨位置机会是它的子集。不同偏移匹配单条最多 256 行，所以不能重现本次整段跳过。
- 仅要求连续 9 个 token 时，移位匹配并集可以达到 532,256 行。大量微小重复与长正文命中差别很大。每个片段都需重算 8 个接缝 token，当前实现每请求最多复用一次，不能拿所有短窗口并集宣称可跳行数。
- 枚举结果文件 `hypic-plugin-engineering/diag051/opportunity62.json` 的 SHA-256 为 `6ec3b9f1ac840d4c0683ced9987fbb2318f042f340d145cb0692301b22b1f98c`。

## 验证设计

这次只验证归档插件在新栈的加载与效果。复用实际安装包和旧版公开文档，未修改框架，也没有修改算法或重新训练。A、B 各启动一次独立服务。A 的插件白名单只有镜像自带的五个条目，推理进程不加本项目的 Python 路径。B 在完全相同的服务参数上，仅增加插件搜索目录、入口和 HYPIC 专属开关。端口、进程号、证据目录各自独立。脚本没有启用其他计算优化。

| 项目 | 历史 +38.04% | 本轮工程复验 | 正式目标 |
|---|---|---|---|
| 模型 / 框架 | Qwen3.6-27B / 0.23 | Qwen3.8-27B / 0.30 | 同本轮 |
| 原生配置 | 异步，APC 开，无 MTP | 同步 eager，APC 开，MTP1 | 同步 eager，APC 开，MTP1 |
| A 的隔离 | 同服务已注册插件，请求级关闭 | 原生服务进程无增量插件 | 同本轮 |
| 输入 / 输出 / 并发 | 32768 / 1024 / 16 | 32768 / 512 / 1 | 32768 / 512 / 32 |
| 输入与计量 | 40 个错位热文档请求，三对 | 原清单首尾两条，单次 A 与 B | 冻结 32 路同时放行，三对 |
| 正文 | 16,384 token 同一公开文档 | 同一文档，偏移 3264 和 5760 | 共享前缀大部分已由 APC 消除 |

历史 +38.04% 由 118.63 到 163.75 输出 tok/s，属于旧负载的三对平均值。同期两种调度共 240 对完整输出逐 token 一致的为 0。详见[历史报告](HYPIC_V2P2_VALIDATION.md)。本轮单流测试不能给出老协议的复现百分比，也不能代替 BS32 测试。

### 为什么要单独保留这份 A

先查了现有结果。旧 0.30 的 16K 诊断在同一已加载插件的 worker 里按请求关闭复用，无法排除插件常驻影响。另一个 BS32 纯原生对照使用不同的输入、步预算和并发。两者都不符合这一次的条件。本轮原生服务一次完成两条计量请求，复用前检查服务、硬件、上游文件、工作负载、参数、预热和计时口径。只修 B 时保留 A 的哈希和目录，不能把多次引用同一个 A 当作独立重复。

### 输入、调度和指标

- yyp 的物理 2–5 映射为逻辑 0–3，4 张 Ascend 910B4，BF16 TP4，FP32 SSM，vLLM 0.30.0+empty、vLLM-Ascend 0.30.0，单草稿 MTP。两组相同的 21504 步预算和 0.82 显存比例沿用既有整段试验。原生 BS32 预算 8064 无法容纳整段复用所需的 16384 行与后续行。最大序列数设为 32，诊断客户端实际并发为 1。
- 两组均先单独提交同一公开正文和 3072 token 公共前缀，各输出 1 个 token。随后按原 41 条清单的索引 1、40 顺序计量。两次预热均排除在稳态统计之外，冷启动、建缓存成本另列。输入和采样请求体相同，没有对 B 请求插入专用参数。温度 0，seed 0，忽略 EOS，长度固定。沿用本机归档，原始输入、张量、输出与日志留在 yyp。
- 以 HTTP SSE 里首个带输出 ID 的事件计首 token。TTFT 从请求提交算起，TPOT 为首末 token 时间差除以 511，E2E 到整个响应读取完成。两请求时延取算术平均，吞吐按 1024 除以首个提交到末个完成的秒数。百分比一律按 100 × (B/A − 1)，吞吐正值好，时延负值好。没有足够样本估计生产分布。
- 计量时关闭 profiler 和逐元素回读，以真实四秩的正文摘要、命中位置、状态层覆盖、跳行数和实际响应 ID 检查路径。原始 SSE、请求体和逐事件时间另行重算。该检查不代表所有中间张量逐字节相同。数值判断保留原门槛，不能用时延改善抵消输出分歧。

## 证据与限制

| 原机对象 | 定位 / SHA-256 |
|---|---|
| A，2026-12-17T18:02:18Z 至 2026-12-17T18:06:22Z | `hypic-reload62-A.1IXhBODj` |
| B，2026-12-17T18:06:22Z 至 2026-12-17T18:10:26Z | `hypic-reload62-B.ucTnJx7f` |
| A 所有请求及插件相关文件清单 | `a8d96b0f767f1b16f0d35d94fc4c0d6b1d5030514acf4da4c7aae4db1b0ae177` |
| B 所有请求及插件相关文件清单 | `bd8f3f8a5693491f5b00d89fe7fab79461ca16e1c35a74540b6e0d50d2af5cab` |
| 规范化服务进程环境 | `715c1c468e5cc39a6381ade61af714185d89cc85d354e4da834d030d22cd77c7` |
| 冻结输入清单 | `82b82a0bf20f1838735983bd5f43216daeb203f72f5288e6c9c0dba481182932` |
| 独立重算 audit.json | `727b616f37e3b05b8410ed2ec5f1bc9f2b70c8da74549e70a01858e283627644` |
| 两套软件包文件树 | `20e330be504ab853ae7e6256e3f7a8fb69ff37b59a4d57f29dafa12223b23488` |
| A、B 原生服务日志 | `945e3931b30a331bcc2930f6613e9245f440b1becc2e6cdde640575fb80da586` 与 `56c0aad2b606820a45cccd51c4647753394a2d4e019672f0a51741334648a2db` |

- 原机清单文件在 `hypic-paper62-v1`。A、B 进程环境审计分别记录在 `A-live.json` 和 `B-live.json`。只检查影响性能的环境字段和插件选择。原始工作区收据与敏感内容不上传。服务自带的 `ascend_service_profiling` 是注册项，两边均有，未启动采集。
- 依据原机保存的镜像清单 `61584d790fa3668e7c43f0eb50a3e3a86d94b3eed15bce5ac82391ed383df229` 校验 16 层及镜像配置。vLLM 的 3090 个文件和 vLLM-Ascend 的 1991 个文件均和镜像相符，排除 Python 缓存。该审计覆盖包目录，不等价于主机所有文件可信。原始完整比对为 `hypic-pairs61-v1/framework.json`，摘要 `61c56235696e703aa97fcb37eb8d1996278f3f83cb4839fcb9f40252d0cc4c63`。并行尝试的另一种读取方式未产生有效回执，不用于判断。归档检查在主机 CPU 上与服务运行部分重叠，单对结果不支持排除环境噪声。
- 两组均一次启动、正常退出，退出时 Python 资源跟踪器均提示回收 6 个共享内存对象。服务退出后另查四卡均无运行进程。独立判定器重读响应后摘要与首次结果相同。
- 旧等待控制器只做计划检查，已在正式原生服务开始后退出，没有重复启动 A。实际执行入口为 `hypic-paper62-v1/launch_once.sh`，日志为 `launch.log`，记录作业 `0339`。两组都具备原生 worker、runner、GDN、元数据构建器及模型配置的指纹校验。独立配对是在已核验的原生计划上运行。

## 原机重算与安装

### 加载已测试的 wheel

运行栈已安装 vLLM 和 vLLM-Ascend 0.30。以下只对插件组的进程生效。wheel 仅包含 19 个 Python 源文件和 5 个发行元数据文件，不含框架、启动器、权重、数据集或测试脚本。既有框架的源码与模型、缓存和调度接口仍有版本约束。完整包 SHA-256 为 `6bdea04dc2e0e19df1dee9ba84fa9b49e9805db32db75d710183317706c9df66`，包内模块树指纹为 `9fa75d60e0dfb59c0edf230a440ed3ec54a44373e47f5aa94feb58dde625b54c`。源码重新打包后 ZIP 元数据可能变化，应独立核对模块。

```bash
P=/home/chicaihong/ascend/qwen36-resume.61jWrLqC
R=$P/execution-20261202T131927Z/continuation-7d-20261217T090302Z
V=$P/model-tuning-lab/projects/hypic-paper-ascend-20261209/validation
H=$R/hypic-paper62-v1
I=$R/hypic-plugin-engineering/iso05
F=/home/chicaihong/ascend/hypic-paper-fp32-20261209.igpkv2sv/hypic_32k_tp4_manifest.json
W=$I/wheels/hypic_ascend-0.3.0.dev5-py3-none-any.whl
sha256sum "$W" "$F"
```

这次直接复用 `$I/site` 中已经安装的 wheel。其他已授权、相同栈的隔离环境可以另建临时目录安装。该步骤不会安装运行时依赖。

```bash
T=$(mktemp -d)
python3 -m pip install --no-deps --no-index --target "$T/site" "$W"
PYTHONPATH="$T/site" python3 -B -c 'from hypic_ascend.plugin import source_hash; print(source_hash())'
```

以下为两组的服务配置差异，实际服务启动命令保存在各自的 `launch.json`。仅在原生环境启动时沿用已有白名单。B 要指定 `v2p2`，因为该包在 0.30 默认的 `projection` 仅尝试首层复用。白名单只授权本次公开正文的 token 摘要。HTTP 请求先提交该正文一次，随后提交包含相同正文、前后有其他内容的请求。任意负载或安装后未显式启用都不能保证命中。

```bash
BASE=ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model
# A 使用 VLLM_PLUGINS="$BASE" 与原有框架路径
# 下列设置仅进入 B 服务的子进程
export PYTHONPATH="$T/site"
export VLLM_PLUGINS="$BASE,hypic_ascend"
export HYPIC_ENABLE=1 HYPIC_MODE=v2p2 HYPIC_VERIFY=0
export HYPIC_PHYSICAL_NPUS=2,3,4,5 HYPIC_RECEIPTS="$T/workers"
export HYPIC_PUBLIC_SHA256=93ba1ffd678a3f620f843019138ae6b380d907ff5115f8fa020c1eee43bd5110
```

重启服务并去除上述 B 专有变量、还原原生插件列表和 Python 搜索路径即可撤销。仅适用于已核对的环境，不默认在生产环境启用。

### 复核已有 A 与 B，无需再次上卡

在没有上述插件专用变量的 shell 中设置前面的路径。下列操作只读取已完成结果，原始数据保存在原机。

```bash
A=$R/hypic-reload62-A.1IXhBODj
B=$R/hypic-reload62-B.ucTnJx7f
(cd "$A" && sha256sum --quiet -c SHA256SUMS && sha256sum --quiet -c "$H/A-files.sha256")
(cd "$B" && sha256sum --quiet -c SHA256SUMS && sha256sum --quiet -c "$H/B-files.sha256")
python3 -B "$V/audit_hypic_v2p2_reload.py" "$A" "$B" "$F" | sha256sum
sha256sum "$H/audit.json"
python3 -B "$V/compare_hypic_sources.py" "$V/../monkeypatch/v2p2" "$I/site/hypic_ascend"
python3 -B "$V/audit_hypic_opportunity.py" "$P/execution-20261202T131927Z/qwen38-c32-frozen-tokens.json"
```

[实际请求和计时入口](../validation/reload_hypic_v2p2.py) 读取冻结的原生计划、原输入清单和安装目录。[检查实际服务进程](../validation/observe_hypic_reload.py) 核对 PID 启动标识和性能相关环境，剔除 HYPIC 专属变量后比较摘要。[独立判定器](../validation/audit_hypic_v2p2_reload.py) 从 SSE 和时间戳重算结果，不导入插件。它的退出码指示证据完整性，输出一致性另看 `full_token_match`。

### 重建同条件实验

[本次 MAIN 顺序入口](../validation/run_hypic_reload_yyp.sh) 保留原机路径和原有前序作业退出检查。原始前缀已经使用，禁止覆盖。要复跑单个变更的 B，可在原机原授权仍有效、同一批卡确实空闲、没有现行控制器、A 的两份摘要表通过且输入和配置保持不变时，用唯一目录执行下列步骤。更换插件版本需重新固定源码、wheel、入口与判定器的指纹，并重新做状态资格验证。

```bash
TAG=hypic-reloadB-$(date -u +%Y%m%dT%H%M%SZ)
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
bash "$R/main-device-stage.sh" "$TAG" timeout -k 90s 1800s \
    python3 -B "$V/reload_hypic_v2p2.py" B \
    "$R/hypic-v030-native-c32.nRyY1PyH/native/ENTRY_PLAN.json" "$F" "$I/site"
```

该命令用于受控复现，运行前要按目标机器更新授权和时间边界。需要独立新基线时将参数 B 改为 A 并使用新标签。原始基线可复用时不启动 A。
