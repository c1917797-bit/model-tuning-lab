# q38_weave

Qwen3.8-27B BF16 在已安装的 vLLM 和 vLLM-Ascend 0.30.0 上使用的独立 monkeypatch。vLLM 通过 `vllm.general_plugins` 加载 `q38_weave = tw_live:register`。

| 输入档位 | 源码与入口 | wheel | 服务最大长度 |
| --- | --- | --- | ---: |
| 32K | [site32](site32/) · [tw_live.py](site32/tw_live.py#L301) | [32K 安装包](wheels/q38_weave-0.1-32-py3-none-any.whl) | 33,280 |
| 64K | [site64](site64/) · [tw_live.py](site64/tw_live.py#L434) | [64K 安装包](wheels/q38_weave-0.1-64-py3-none-any.whl) | 66,048 |

两个构建的包名和版本相同，入口及 VTC 实现有差异。每个新服务进程只选一个。当前版本适用于原测试的 910B4 物理 2–5 卡、TP4 和 vLLM-Ascend 0.30.0，包含栈版本、设备和输入形状检查。使用前核对适配条件。

## 启用插件

在本目录下操作。以下示例为独立的候选服务准备环境，使用原生启动栈的 Python。设置 `k=64` 可选择 64K。每次准备新的可写目录。

```bash
set -euo pipefail
umask 077
k=32
sha256sum -c SHA256SUMS
RUN=$(mktemp -d)
python -m pip install --no-index --no-deps --no-compile --target "$RUN/site" \
    "wheels/q38_weave-0.1-$k-py3-none-any.whl"
mkdir "$RUN/q38_weave"
export PYTHONPATH="$RUN/site"
export Q38_WEAVE_DIR="$RUN/q38_weave"
export Q38_WEAVE_MODE=measure
export VLLM_PLUGINS=ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model,q38_weave
```

随后在上述环境中使用原生服务的启动命令，保持 MTP1、APC、FULL_DECODE_ONLY、8,064 行预算、最多 32 条序列以及本档服务上限。原机使用的插件名单如上，若已有不同的插件名单，请先核对兼容性。直接使用源码时可跳过 pip 这一步，将 `PYTHONPATH` 指向本目录的 `site32` 或 `site64` 的绝对路径。

检查 `$RUN/q38_weave` 里的四秩日志及实际调用记录。仅安装并不能证明混合批命中。回退时关闭候选服务，在未设置上述增量的原生环境中启动。

[构建和校验方法](../../tools/tokenweave_20261218/PAPER166.md) · [验证进度与限制](../../tools/tokenweave_20261218/PAPER164.md) · [历史计时](../../tools/tokenweave_20261218/PAPER157.md)
