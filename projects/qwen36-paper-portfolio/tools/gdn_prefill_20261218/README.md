# Qwen3.8-27B 混合预填充的 GDN 数据搬运诊断

使用 yyp 的 vLLM、vLLM-Ascend 0.30.0、BF16、FP32 递推状态、TP4、PCP1。保留原生 APC、MTP1、FULL_DECODE_ONLY、分块与调度。两个插件均默认关闭，运行时各自用 vLLM general plugin 挂载。此目录不含新算子、权重、真帧或私有源码。

## 先看能节约多少

[同协议 Q32 图模式原生 A](../q38_monthly_20261218/README.md) 在 32768 输入、固定 512 输出、32 路同时放行时，墙钟 123.856 秒，混合 70 步共 87.719 秒。固定输出量下达到整模 +30% 至少须净省 28.582 秒。若其它时间固定，单靠这些混合步平均每步须省约 408 毫秒。分摊到每步串行的 48 次 GDN 约为每次 8.51 毫秒。这里包含注意力、前馈和通信等耗时，不能将这段时间全归因于 GDN。两个插件只作为可组合的局部优化。独立耗时和整模收益分开报告。Q64 要用自己的实测数据复核。

## 两个独立入口

| 变量 | 预填充布局 | 混合批拆分和回填 |
|---|---|---|
| 入口名 | `gdn_prefill_probe` | `gdn_split_probe` |
| 入口函数 | `gdn_prefill_probe:register` | `gdn_split_probe:register` |
| 模式 | `GDN_PREFILL_MODE` | `GDN_SPLIT_MODE` |
| 新的绝对输出目录 | `GDN_PREFILL_OUT` | `GDN_SPLIT_OUT` |
| 核对间隔 | `GDN_PREFILL_EVERY` | `GDN_SPLIT_EVERY` |

- [预填充布局](gdn_prefill_probe.py)针对标准设备适配层。卷积结果已经是按头连续的物理布局。保持该布局，沿最后一维执行原有 Q/K 归一化，V 直接进入原生 FLA。保留原始状态转置、门控、分块索引与融合调用参数。带空片段、异常形状等情况走原生，审计会标出覆盖不足。验证模式对同一适配层输入交替先运行原生或候选，比对输出和末态的每一位及有限性，外层只散写一次状态。该模式会计时和同步，不能用于正式吞吐测量。
- [混合批拆分和回填](gdn_split_probe.py)通过 SHA-256 校验已安装的 `ops/gdn.py` 和 `ops/gdn_attn_builder.py`，仅在内存中替换原生 `_forward_core` 的三个数据搬运位置。先看构建器的 CPU 请求掩码。投机和其余请求各为一段时，原生稳定分组维持段内次序，按原生索引长度对 QKV、g 和 beta 分别切两段，必要时才转连续。不同类别交错时保留索引拆分。两种路径都直接写原输出区，保留填充行。验证模式先逐项核对连续段的真实设备索引，再逐位比对所有改动的拆分和含填充的回填结果。原生参照只重算搬运，卷积和 GDN 状态均只推进一次。异常立即结束，禁止对同一帧再进一次原生状态路径。
- `observe` 仅计数，`verify` 运行候选及独立局部对照，`candidate` 运行候选并记录覆盖。全量检查取间隔 1。间隔 49 可用于抽样排错，不能替代全量。两个候选应各自与未加载插件的 A 对照。有价值后再单独测组合。停用时移除入口与对应环境变量并启动新进程。

## 离线检查与运行

在本目录运行。验收器只需 Python 标准库，张量布局的 CPU 单测另用 NumPy。源码校验使用目标机真实安装目录，无须启动模型或加载 torch。

```bash
python3 -B test_probe.py
python3 -B audit_split.py --self-test
python3 -B gdn_split_probe.py --self-test
OPS=/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk/rootfs/vllm-workspace/vllm-ascend/vllm_ascend/ops
python3 -B gdn_split_probe.py --check-source "$OPS"
```

[现有诊断入口](../mixed_q38_20261218/mp_run.py)用独立 `.dist-info` 挂载源码。将上述单文件插件与该入口及其配置放到同一个全新执行目录，保持字节不变。此目录的 `pyproject.toml` 仅注册预填充布局插件。混合批插件沿用独立 staging，无须修改服务的安装包。[split.json](../mixed_q38_20261218/split.json)同时加载线性层计时插件，仅用于诊断。若需单独归因，配置的 `plugins` 列表只保留 `gdn_split_probe` 项，仍保留原生入口。实际启动由已通过授权、资源与截止检查的 MAIN 调度。先执行 plan，再由 MAIN 在新的输出目录执行 run。与 A 对照时保留原输入、预热、并发、最大批预算、图和采样。

```bash
# D 为独立执行目录，H 为 q38_monthly_20261218 的同版本辅助脚本目录
python3 -B "$D/mp_run.py" plan "$H" "$D/split.json"
# 下面的 run 仅在 MAIN 里执行
python3 -B "$D/mp_run.py" run "$H" "$D/split.json"
```

## 验收边界

```bash
# STAGE 是这一次 MAIN 作业根目录
TRACE="$STAGE/candidate/gdn_split_probe"
python3 -B audit_split.py "$TRACE" --mode verify
python3 -B audit_split.py "$TRACE" --mode verify --engine-log "$STAGE/candidate/server.stdout"
python3 -B "$D/audit_mix.py" "$H" "$D/split.json" "$STAGE"
# 单独复核另一条布局路线时用其自己的输出目录
python3 -B audit.py "$GDN_PREFILL_OUT" --mode verify
```

[audit_split.py](audit_split.py)检查文件数、秩与进程、模式、源码摘要、步号、请求数、总行数、投机请求数、返回标志、两种分段、拆分、回填和验证计数。四个秩必须逐步一致。原地复判若有相邻 `ENTRY_PLAN.json`，还会核对实际部署文件、启用项与输出目录名。严格模式要求每步 48 次调用，全程至少命中一批连续排布，无回退。连续步每秩 288 次拆分，至少 192 段门控输入可作为视图。交错步不替换任何拆分。两种情况下每秩均直接回填 48 次。验证必须覆盖所有改动。失败退出码 2。

仅有四份插件回执能证明记录内的覆盖。四秩一起漏掉末尾、每次调用的唯一层名及真实请求身份无法从聚合计数独立恢复。若有完整同步 MTP1 引擎日志，使用 `--engine-log`。以生成行数减生成请求数推断单草稿请求数，预填充总行数必须足以证明至少一条请求超过两行。日志有跳号、排布歧义或口径不符时停止归因。也可用 `--expected-geometry FILE` 提供独立调度记录计算的按序 JSON 数组，每项仅包含 `requests`、`scheduled` 和 `spec` 三个整数。只有步数时，`--expected-steps N` 仅检查长度。外部口径必须覆盖同一服务内所有满足条件的混合步，禁止从插件日志自身回填。

`full_recorded_transform_check` 仅表示已记录的数据搬运逐位核对。状态跨步、数值参考、34 条完整 SSE、调度、抢占、APC、清理、性能及精度须另验。额外计时、同进程局部双算和诊断插件耗时均不能充当三轮正式收益。
