# q38_weave 历史开发目录

当前候选与交付包均从 [Weave 主线](../../README.md)进入。本目录源码对应 0.2.1，下方保留当时的安装和复核记录。

[独立设备映射版 0.3.0](../../releases/q38_weave/0.3.0/README.md)　不限定物理卡号，沿用 vLLM worker 的设备。已通过两档安装和混合命中检查。

**正式交付 [q38_weave 0.2.0](../../releases/q38_weave/0.2.0/)**　[安装及回退](INSTALL_020.md) · [冻结源码](../../releases/q38_weave/0.2.0/plugin/src/q38_weave/) · [实测 wheel](wheels/q38_weave-0.2.0-py3-none-any.whl) · [交付报告](../../reports/Q38_WEAVE_020_RELEASE.md)。两档使用同一个 wheel。下方开发目录及示例属于 0.2.1，正式部署请使用上面的冻结版。

## 开发候选 0.2.1

Qwen3.8-27B BF16 混合预填充插件。**安装一次，32K 和 64K 服务共用 [q38_weave 0.2.1](wheels/q38_weave-0.2.1-py3-none-any.whl)**。[源码](src/q38_weave/)仅包含一个 `vllm.general_plugins` 入口 [q38_weave:register](src/q38_weave/__init__.py)。保留已安装的 vLLM 和 vLLM-Ascend 0.30.0。

0.2.1 为候选版本，尚未通过完整交付验收。0.2.0 的三轮测量仅适用于[旧版 wheel](wheels/q38_weave-0.2.0-py3-none-any.whl)。[旧版源码](https://github.com/c1917797-bit/model-tuning-lab/tree/c4a9f52102facc1d0fc91fe451677f281dfe23d6/projects/qwen36-paper-portfolio/plugin/q38_weave/src/q38_weave)与其一一对应。

## 安装和加载

用户只需要一个 wheel。先正常安装 vLLM 和 vLLM-Ascend 0.30.0，确认原生服务能在下表的配置下启动。用运行该服务的 Python，在 wheel 所在目录执行以下命令。若使用仓库副本，先进入本目录下的 `wheels/`。先清除旧插件的 `PYTHONPATH` 挂载。无需安装本仓库、替换框架文件或启动旁路进程。

```bash
WHEEL=q38_weave-0.2.1-py3-none-any.whl
echo "fa3580638bbbad3f7f1d4d071dede8bba107485fcb0fabcd60d7852bed1eda93  $WHEEL" | sha256sum -c - &&
python -m pip install --no-deps --no-index "./$WHEEL"
```

安装后可在同一环境检查入口。只读元数据，不会初始化设备。

```bash
python - <<'PY'
from importlib.metadata import entry_points
ep, = [e for e in entry_points(group="vllm.general_plugins") if e.name == "q38_weave"]
assert ep.dist.version == "0.2.1" and ep.value == "q38_weave:register"
print(ep.dist.version, ep.value)
PY
```

**仅在候选服务的启动环境中**增加一个 `VLLM_PLUGINS` 设置。以下示例在已有名单上追加插件，未设置时使用 yyp 的原生名单。如果环境还有其他插件，请保留完整的原生名单。仅安装 wheel、未明确列出 `q38_weave` 时，入口保持原生行为。

```bash
export VLLM_PLUGINS="${VLLM_PLUGINS:-ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model},q38_weave"
```

继续执行原来的 `vllm serve` 命令。无需通过命令行选择插件档位。基线和候选均使用原实验的 `HCCL_DETERMINISTIC=true`、`VLLM_USE_V2_MODEL_RUNNER=0`、TP4、MTP1、APC、FULL_DECODE_ONLY、`--max-num-seqs 32 --max-num-batched-tokens 8064`。设备为 910B4 物理 2–5、逻辑 0–3。版本、原生源码、物理映射、模型结构和形状仍有保护条件。

| 原生服务配置 | 目标输入和输出 | 自动选择 |
| --- | --- | --- |
| `--max-model-len 33280` | 32,768 + 512 | 共用投影重叠与混合批 VTC 路径 |
| `--max-model-len 66048` | 65,536 + 512 | 同一主路径，额外开启权重常驻布局和 VTC 形状检查 |

策略在 worker 初始化时选定。64K 服务接收较短输入仍使用 64K 策略。切换服务上限需启动新进程，无需重装。其他服务上限暂未开放。实际是否走优化仍取决于混合批条件。

64K 的 `measure` 需要 `--gpu-memory-utilization 0.94` 和自动 KV 容量。不要设置 `--num-gpu-blocks-override` 或 `--kv-cache-memory-bytes`。图捕获完成后若设备可见空闲不足 953 MiB，或无法分配并归还 945 MiB 的临时工作区，启动会失败。检查每个进程的 `weave-post-guard` 记录。该测试只检查启动时空间，持续运行仍需核查显存压力。首次进入大混合形状和随后首次进入大奇数行形状，各释放一次未使用的分配器缓存。32K 服务和独立校验模式沿用原有探测方式。

默认 `measure`。日志包含 `q38_weave 0.2.1 max_model_len=...` 和每个 worker 的目录。可选设置 `Q38_WEAVE_DIR="$(mktemp -d)/q38_weave"` 并导出，统一收集本次新服务的四秩日志。每次用新目录。检查 `vtc22/vtc22-*.jsonl` 中的 `bound`、`mixed`、`hits` 和回退计数。64K 权重记录在相邻的 `q38_resident38`。设置 `Q38_WEAVE_MODE=verify` 仅用于数值检查。回退时关闭候选服务，恢复原生名单并重新启动。

## 确认与回退

1. 在新进程的启动日志中确认四个不同的 worker 都打印 `q38_weave 0.2.1 max_model_len=...`。只看到 Python 入口不能证明模型已实际走优化路径。
2. 发送混合预填充请求，检查每个 worker 的 `vtc22` 记录是否出现命中。纯解码或不满足形状条件时允许回退。
3. 回退时关闭候选服务，在原启动环境去掉 `,q38_weave`。原来未设置名单时恢复 `unset VLLM_PLUGINS`。用原命令重启。运行中修改环境变量不会撤销已安装的钩子。彻底卸载可执行 `python -m pip uninstall q38-weave`。

## 复核

[三轮独立原生复核](../../tools/tokenweave_20261218/PAPER285.md)覆盖 0.2.1 的三份 64K 正式输出。同序诊断 96/96 相同，原始自由排批仍为 14/96。入队控制和短题收包试验均未打入 wheel。

[0.2.1 的双档逐 token 诊断](../../tools/tokenweave_20261218/PAPER270.md)在两侧共用的独立复验客户端上，每档单轮各 32/32 条长请求全等。该客户端无需装入模型服务。更改传输条件的诊断不代替原协议和任务精度。

[0.2.1 的 64K 正式配对](../../tools/tokenweave_20261218/PAPER254.md)三轮吞吐增益中位数为 **15.06%**，自由调度 14/96 条完整序列一致。此结果只适用于报告中的硬件与配置。

[0.2.1 双档普通安装实测](../../tools/tokenweave_20261218/PAPER248.md)已确认同一 wheel 由原生入口加载。两档各四个 worker 在默认模式实际执行优化。64K 这次运行出现额外的前缀缓存命中，未计入性能收益。自由调度和精度无损仍待通过。

[插件验证报告](../../reports/Q38_WEAVE_VALIDATION.md)列出历史吞吐、精度、已知分歧及统一包测试范围。0.1 的 [site32](site32/)、[site64](site64/) 和两个历史 wheel 仅用于复核[原实验](../../tools/tokenweave_20261218/PAPER166.md)。复核历史结果使用其对应的 wheel。
