# q38_weave

Qwen3.8-27B BF16 混合预填充插件。**安装一次，32K 和 64K 服务共用 [q38_weave 0.2.0](wheels/q38_weave-0.2.0-py3-none-any.whl)**。[源码](src/q38_weave/)仅包含一个 `vllm.general_plugins` 入口 [q38_weave:register](src/q38_weave/__init__.py)。保留已安装的 vLLM 和 vLLM-Ascend 0.30.0。

## 安装和加载

在本目录下，用实际运行 vLLM 的 Python 安装。建议在干净的虚拟环境执行。若旧服务通过 `PYTHONPATH`、`--target` 挂载 0.1，先从新服务环境移除旧目录，避免两个同名入口。

```bash
set -euo pipefail
sha256sum -c SHA256SUMS
python -m pip install --no-deps --no-index ./wheels/q38_weave-0.2.0-py3-none-any.whl
```

基线服务保持原生配置，插件默认不接管。候选服务在**同一份原生启动脚本**中将 `q38_weave` 追加到原生插件名单。以下为 yyp 的原生名单与增量。若已有明确名单，保留其值。

```bash
export VLLM_PLUGINS="${VLLM_PLUGINS:-ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model},q38_weave"
```

继续执行原来的 `vllm serve` 命令。无需通过命令行选择插件档位。基线和候选均使用原实验的 `HCCL_DETERMINISTIC=true`、`VLLM_USE_V2_MODEL_RUNNER=0`、TP4、MTP1、APC、FULL_DECODE_ONLY、`--max-num-seqs 32 --max-num-batched-tokens 8064`。设备为 910B4 物理 2–5、逻辑 0–3。版本、原生源码、物理映射、模型结构和形状仍有保护条件。

| 原生服务配置 | 目标输入和输出 | 自动选择 |
| --- | --- | --- |
| `--max-model-len 33280` | 32,768 + 512 | 共用投影重叠与混合批 VTC 路径 |
| `--max-model-len 66048` | 65,536 + 512 | 同一主路径，额外开启权重常驻布局和 VTC 形状检查 |

策略在 worker 初始化时选定。64K 服务接收较短输入仍使用 64K 策略。切换服务上限需启动新进程，无需重装。其他服务上限暂未开放。实际是否走优化仍取决于混合批条件。

默认 `measure`。日志包含 `q38_weave 0.2.0 max_model_len=...` 和每个 worker 的目录。可选设置 `Q38_WEAVE_DIR="$(mktemp -d)/q38_weave"` 并导出，统一收集本次新服务的四秩日志。每次用新目录。检查 `vtc22/vtc22-*.jsonl` 中的 `bound`、`mixed`、`hits` 和回退计数。64K 权重记录在相邻的 `q38_resident38`。设置 `Q38_WEAVE_MODE=verify` 仅用于数值检查。回退时关闭候选服务，恢复原生名单并重新启动。

## 复核

[插件验证报告](../../reports/Q38_WEAVE_VALIDATION.md)列出历史吞吐、精度、已知分歧及统一包测试范围。0.1 的 [site32](site32/)、[site64](site64/) 和两个历史 wheel 仅用于复核[原实验](../../tools/tokenweave_20261218/PAPER166.md)。新服务统一使用 0.2.0。
