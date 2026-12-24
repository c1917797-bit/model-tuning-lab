# 可独立构建的昇腾推理插件

**从 main 即可取源码、构建、安装和复核**。各版本的 `source/` 只含插件代码与构建配置。仓库自身的包不会安装它们。实验分支后续改动不覆盖这里的版本。

| 用途 | 源码 | 版本清单 | 当前证据 |
| --- | --- | --- | --- |
| 复验 0.30 自动前缀 | [hypic-prefix 0.2.0.dev1](hypic-prefix/0.2.0.dev1/source/) | [源码与原包摘要](hypic-prefix/0.2.0.dev1/SOURCE.json) | Qwen3.8-27B，热前缀三轮平均吞吐 +38.06%，长回答仍有差异。[服务和测试命令](../examples/hypic-prefix-replay/README.md) |
| 查旧栈结果 | [v2p2](hypic-v2p2/2.2.0/source/) | [清单](hypic-v2p2/2.2.0/SOURCE.json) | Qwen3.6-27B，0.23.0，异步 +38.04%。依赖历史图和 worker 配置，仅供历史复核。[报告](https://github.com/c1917797-bit/model-tuning-lab/blob/101a724f9805cc2cd366dc10d22188c6a6e480df/projects/hypic-paper-ascend-20261209/reports/HYPIC_V2P2_VALIDATION.md) |
| 0.30 原生 MTP1 与 APC 混合预填充 | [q38-weave 0.2.0](q38-weave/0.2.0/source/) | [清单](q38-weave/0.2.0/SOURCE.json) | 单 wheel，32K 和 64K。安装栈入口检查通过，尚无该构建的整模结果。历史 0.1 单轮 +10.55% 和 +15.60% 分列在[验证报告](https://github.com/c1917797-bit/model-tuning-lab/blob/101a724f9805cc2cd366dc10d22188c6a6e480df/projects/qwen36-paper-portfolio/reports/Q38_WEAVE_VALIDATION.md) |

三者都未获生产无损验收。实验版本的留存与生产发布分别判定。不同版本、原生开关和负载的收益不可相加。

## 从干净检出构建

在仓库根目录执行，使用 Python 3.11 或 3.12，预装 pip、setuptools ≥68 和 wheel。下例在新目录构建并独立安装，同一服务只选一个插件。可把归档名替换为 `q38-weave/0.2.0`。不要直接在归档源码中安装或编译。

```bash
set -euo pipefail
umask 077
RUN=$(mktemp -d)
ARCHIVE=hypic-prefix/0.2.0.dev1
python -B scripts/build_delivery.py
python -B scripts/build_delivery.py "$ARCHIVE" --out "$RUN/wheels"
python -B scripts/build_delivery.py "$ARCHIVE" --verify-wheel "$RUN"/wheels/*.whl
python -m pip install --no-deps --no-index --no-compile --target "$RUN/site" "$RUN"/wheels/*.whl
```

构建脚本只从干净的源码副本离线构建，检查源码文件清单、SHA-256、wheel 内每个模块、版本、注册入口。清单来自可信提交时才能用于验证来源。打包工具、时间戳和元数据可能导致 wheel 整包摘要不同。需要比对原包时同时核验 `original_wheel_sha256`。原包摘要未知的版本仅能核对源码。

**HYPIC** 使用[独立启动和三轮验证](../examples/hypic-prefix-replay/README.md)。不要为这个版本启用 MTP 或原生前缀缓存。

**q38-weave** 使用已安装的 vLLM、vLLM-Ascend 0.30.0，保持 TP4、910B4 物理 2–5 映射逻辑 0–3、MTP1、APC、FULL_DECODE_ONLY、8064 行预算、最多 32 条序列、确定性 HCCL 和 v1 runner。下列环境用于已有启动脚本。若要从头启动，请在干净环境使用[服务与双档复核命令](q38-weave/0.2.0/REPLAY.md)。两种方式选一种，避免重复追加插件。原生组需要全新的环境。

```bash
export PYTHONPATH="$RUN/site${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_PLUGINS="${VLLM_PLUGINS:-ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model},q38_weave"
export Q38_WEAVE_DIR="$RUN/q38_weave"
```

检查各个 rank 的实际命中，不能用启动成功代替性能、数值或精度。关闭候选服务后，从原生环境重启，去掉插件路径、开关和专用目录变量。核实插件标记消失、原生请求正常且设备资源释放。

## 后续版本

每个可交付版本保留新的版本目录、可构建源码、构建元数据、`SOURCE.json`、独立报告、复核入口与回退步骤。禁止覆盖已实测版本。来源受限时保留允许公开的制品索引、缺件和授权边界，不能把缺件版本标为可独立交付。不要提交权重、密钥、原始问题、张量、运行日志或历史设备授权。
