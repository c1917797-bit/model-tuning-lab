# HYPIC 自动公共前缀插件使用指南

试验版 `hypic-prefix 0.2.0.dev1`。SHA-256 为 `8d9631017829be91d6e9f07a1c4b5301cfec56786a0bb743eab0a27e35032c93`。安装包只含三份 Python 实现和包元数据。无需修改 vLLM、vLLM-Ascend、CANN、模型权重或客户请求。请在单一信任域的独立服务评估。

## 如何启用

让平台分配四张可见 NPU，先把 `MODEL` 设成实际 Qwen3.8-27B 模型目录。以下命令使用本轮验证配置。服务端口可换。现有服务如果设置了 `VLLM_PLUGINS` 白名单，需要保留原列表并加入 `hypic_prefix`。默认插件发现无需另设白名单。

```bash
# 在已装好 vLLM 0.30.0 和 vLLM-Ascend 0.30.0 的服务环境中执行
python3 -m pip install --no-deps ./hypic_prefix-0.2.0.dev1-py3-none-any.whl
# 如已有正常的 TP4 启动命令且满足下述配置，只在末尾增加 --enable-hypic
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --served-model-name qwen38-27b \
  --dtype bfloat16 --tensor-parallel-size 4 --seed 0 --max-model-len 40960 \
  --max-num-batched-tokens 40960 --max-num-seqs 32 --gpu-memory-utilization 0.90 \
  --enable-chunked-prefill --no-enable-prefix-caching --mamba-cache-mode none \
  --enable-prompt-tokens-details --enable-logging-iteration-details \
  --mamba-ssm-cache-dtype float32 --kv-cache-dtype auto --language-model-only \
  --additional-config '{"enable_cpu_binding":false}' --async-scheduling \
  --compilation-config '{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,4,8,12,16,24,32],"pass_config":{"enable_sp":false}}' \
  --enable-hypic
```

日志中应出现 `HYPIC enabled: TP4, automatic prefixes, 2 slots, APC and MTP off`。这只确认启用。若要核查请求命中，在服务启动前另设 `HYPIC_TRACE=1` 和 `HYPIC_TRACE_DIR` 为本次专用且尚不存在的本机绝对目录，启动后查看 `scheduler.jsonl` 和四份 `worker-*.jsonl`。同一请求须有 hot 调度和四份对应 restore。原生 APC 统计不能代替插件命中。开启 trace 会写入请求标识及前缀摘要。请限制目录访问。撤销时删去 `--enable-hypic` 并重启。需要干净基线时另用未装此包的同配置环境。

## 长回答对齐试验

`0.2.0.dev3` 新增与旧开关互斥的 `--enable-hypic-aligned`。保持上面服务参数，改装新 wheel，将命令末尾一行换为下面这一行。做干净原生对照时同样设置 16384 阈值并去掉插件开关，使用无插件的独立环境。

```bash
  --long-prefill-token-threshold 16384 --enable-hypic-aligned
```

阈值是服务的原生分块策略。它会改变此前整段计算的结果，不能在只改候选的情况下把结果归因于缓存。若原生已分成合适的块，只增加插件开关即可。对齐模式最多使用两个真实首块边界，页宽为 128，支持的首块宽度为 1024 到 16384。为确认剩余预算足够，新版要求输入至少有两个完整块。建档碰到残块则走原生，命中连续两次遇到预算不足，下一次由原生调度。原生整段计算 32K 而预算为 40960 时不复用。默认自动选点模式仍保留。

设备验证范围和复跑方式见[长程报告](reports/HYPIC_LONG_DIAG_030.md)。请按 wheel 摘要区分版本。之前的速度数字只属于原实验。

## 当前源码的 dev4 诊断版

`0.2.0.dev4` 的原机 wheel SHA-256 为 `d0b5bc806e7157d7d1c377241b9a036e393133a3a16a6031524331d20d63dc07`。本页开头两段安装示例保留历史包版本。使用当前构建物时安装相应 wheel，开关不变。对齐模式会保留显式关闭 chunked prefill 且提供受支持阈值的组合，用于独立服务对照。固定块长加严格通信实测未能解决自由调度问题。详见[自由调度诊断](reports/HYPIC_FREE_030.md)。调度实验与观测工具在 validation 下，独立 wheel 不安装这些工具。此版本没有通过 MTP1 与 APC 共存验证。

## 使用边界

- 双包兼容范围为 0.30.0，单机单前端、V1、spawn、TP4、PP1、DP1。验证模型为 BF16、16 层注意力和 48 层 GDN 带卷积，FP32 SSM 状态。KV 页长 128、每秩 1 个 KV 头、维度 256。当前不支持 MTP、LoRA、KV 传输或多机。启用时打开异步和分块预填充，关闭原生 APC 及 Mamba 前缀缓存。
- 插件通过运行时读取实际物理卡号，无需填写卡号、前缀长度、文档哈希和输入长度。可变请求受服务上下文及预填充预算约束。每个公共前缀须从第一个 token 起完全相同，按 128 对齐，可恢复部分为 1024 到 16384 token，至少保留 2 个后缀 token。不同偏移的同一文段不复用。短请求、带 cache_salt 或不符合要求的请求走原生。
- 服务最多同时保留两个前缀，每秩每槽检查上限 512 MiB。按最近最少使用淘汰，先匹配已发布的最长前缀。没有匹配时优先保存历史上遇过的最长公共边界，只有摘要的历史最多 4096 条。第一条可能只建到较深边界，第二条才识别较浅公共边界，第三条起才可能命中。先建浅点有可能遮住潜在深点。同一批中尚未发布或受槽位限制的请求可以走原生。无复用时也有额外成本。
- 不同租户请分开服务。插件不会自动判断文本是否可在不同用户间共享。这里的公共前缀指相同 token 序列。是否允许共享由部署者决定。
- 本包不能承诺长回答每个 token 都与原生一致。复现指标和限制参见独立报告。
