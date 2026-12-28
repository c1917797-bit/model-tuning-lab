# q38_weave 0.2.2rc5

[下载独立 wheel](wheels/q38_weave-0.2.2rc5-py3-none-any.whl) · [插件源码](src/q38_weave/) · [完整性清单](SHA256SUMS) · [验证记录](../../../../tools/tokenweave_20261218/PAPER323.md)

**未通过 32K 第 122 分片验收，禁止作为已通过的版本交付。** 仅供复核的候选。32K 和 64K 共用这个包。尚未完成自由调度下的逐 token 无损验收，也没有本版本的正式三轮计时。

## 安装和加载

先确认原版 vLLM 和 vLLM-Ascend 0.30.0 的原生服务能在目标 Python 环境启动。使用该环境的 Python，清除旧版 q38_weave 的额外源码挂载，在下载目录执行以下命令。文件名和 SHA-256 应与实测包一致。

```bash
WHEEL=q38_weave-0.2.2rc5-py3-none-any.whl
echo "4afa56564b52f967ae355c5b19224b6e158a2e0f63a96f28762224c31245632a  $WHEEL" | sha256sum -c - &&
python -m pip install --no-deps --no-index "./$WHEEL"
python - <<'PY'
from importlib.metadata import entry_points
ep, = entry_points(group="vllm.general_plugins", name="q38_weave")
assert ep.value == "q38_weave:register" and ep.dist.version == "0.2.2rc5"
print(ep.dist.name, ep.dist.version, ep.value)
PY
```

为候选服务保留原生插件名单，并追加一次 `q38_weave`。下例在原名单未设置时使用 yyp 的原生名单。如果环境的默认插件不同，请先指定实际所需的原生名单。

```bash
export VLLM_PLUGINS="${VLLM_PLUGINS:-ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model},q38_weave"
```

继续使用原有的 `vllm serve` 命令。无需改框架源文件、加载仓库或附加其他中间件。启动时四个 worker 应打印 `q38_weave 0.2.2rc5` 和对应的 `max_model_len`。仅安装不启用。回退时关闭候选服务并恢复原本的 `VLLM_PLUGINS` 名单，原来未设置时用 `unset VLLM_PLUGINS`，然后启动新进程。

## 运行条件

沿用 [0.2.1 的计算和设备约束](../../README.md)。目标是 Qwen3.8-27B BF16，910B4 物理 2–5 映射逻辑 0–3，TP4，原生 MTP1、APC、FULL_DECODE_ONLY，`VLLM_USE_V2_MODEL_RUNNER=0`、`HCCL_DETERMINISTIC=true`、`--max-num-seqs 32 --max-num-batched-tokens 8064`。32K 服务用 `--max-model-len 33280`，64K 用 `--max-model-len 66048`，后者需 `--gpu-memory-utilization 0.94` 和自动缓存容量。按服务配置选档。请保留所有原生参数和各项保护条件。

短提示收包策略另核对引擎源码摘要、单数据并行和单流水并行、单接收地址等条件。条件不符时该策略保留原收包流程。完整块和小于一块的共享前缀路径首次生效后，分别在空闲时打印一次 `q38_weave intake active` 和 `q38_weave subblock active`。普通长提示没有这类标识是预期行为。验证投影或 GDN 写入要另查四秩日志。

### 冷启动路径

新增路径只处理尚未命中原短前缀策略的普通短文本。队列中已有下一条时，若两条请求来自同一客户端、共享开头四分之一缓存块且尾部不同，首条可先行。下一条仍保留在原队首。保持原生 FIFO、后续调度预算、采样和缓存规则。不会为寻找下一条请求而等待，也不需要维护者的测试程序、历史请求或参考答案。真实进入此路径后首次空闲时打印 `q38_weave cold active`。没有这条记录时，不应把相同结果归因于该策略。

相对 rc3，保留控制消息之后的空闲读取循环，收到第一条实际请求时重新读取插件状态。无需修改已安装的 vLLM 引擎。受控验证使用的并发组件和路径采样均在 wheel 外。

### 短请求在混合预填充时的分批

本版只在单客户端连续遇到小于一块的尾批时考虑分开执行。首次异步调用返回时记下已到的请求数。下次取队列时，若前后两段都能放进原始预算，后段足够大，且没有中止、控制或其他客户端，才先执行先到的一段。所有未处理消息保留在原队列。无快照或边界不适用时保留 rc4 行为。没有题号、参考值、历史排批和额外等待。当前用于回归诊断，空闲时打印 `q38_weave wave` 摘要。

## 从本目录独立构建

```bash
sha256sum -c SHA256SUMS
SOURCE_DATE_EPOCH=1798416000 PYTHONHASHSEED=0 python -m pip wheel --no-deps --no-build-isolation --no-index --no-cache-dir --wheel-dir dist .
sha256sum dist/q38_weave-0.2.2rc5-py3-none-any.whl
```

构建机使用 setuptools 84.1.0。实测包由同一台构建机在干净目录重建后逐字节相同。不同的打包工具可能会改变元数据。
