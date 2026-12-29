# 核验本地 Safetensors 权重

[inspect_weights](../scripts/switch_weight_files.py) 仅读取受信、稳定的本地目录。它使用 Python 标准库，逐块读取权重数据，既不加载模型，也不执行目录中的代码。一次检查会读完整个权重集，建议在占卡前完成。

进入 `scripts` 目录后，可在 Python 中预览摘要。请将路径换成已获准使用的本地目录。

~~~python
from pathlib import Path
from switch_weight_files import inspect_weights

info = inspect_weights(Path("LOCAL_CHECKPOINT"))
print({k: v for k, v in info.items() if k not in ("tensor_info", "shard_hashes")})
for name, item in info["tensor_info"].items():
    if name.endswith("embed_tokens.weight"):
        print(name, item["shape"], item["dtype"])
~~~

## 三种摘要的用途

| 字段 | 参与计算的内容 | 可以发现的变化 |
| --- | --- | --- |
| `index_sha256` | `model.safetensors.index.json` 原始字节。单文件无索引时为 `None` | 索引变化。同一索引下替换数据需另查分片摘要 |
| `shards_sha256` | 文件名排序后的 `[[文件名, 整个文件的 SHA-256], …]`，用与 `switch_trial.digest` 相同的 JSON 规则计算 | 张量数据、文件头、文件名或分片布局变化 |
| `weights_sha256` | 按张量名称排序后的 `[名称, 形状, PyTorch dtype 字符串, 张量原始字节摘要]` 列表 | 同名张量值、形状或类型改变。仅重新分片时保持不变 |

与 [switch_state_capture.weights](../scripts/switch_state_capture.py) 比较前，需要确认两侧具有相同的 `state_dict` 键和持久缓冲区。检查器不会补齐共享权重别名、转换精度、重命名或拆分张量。空张量或大端主机会返回 `weights_sha256=None`，具体原因见 `weights_unmatched`。未知数据类型和无法验证边界的存储格式会被拒绝。

`tensor_info` 按名称返回 `shape`、`dtype`、`shard` 和单张量 `sha256`，可供上层按文本模块前缀核对嵌入矩阵和每个层号。`shard_hashes` 按文件名给出原始文件摘要。`tensors` 和 `shards` 为数量，`total_bytes` 只计张量数据，`parameter_count` 计全部存储元素，包含持久缓冲区，不能直接当作训练参数量。

## 文件边界与复核

- 目录内只能有一个独立的 `.safetensors` 文件，或由标准索引完整覆盖的分片。编号分片须完整。拒绝跨目录引用、链接、重解析点、特殊文件、重复键及未索引分片。请使用本地普通文件副本，勿直接指向带符号链接的缓存目录。
- 索引及每个文件头各限 64 MiB。按元素宽度和形状复算长度，偏移须连续覆盖全部数据。按 1 MiB 分块同时计算张量及分片摘要。文件身份、大小、时间戳或清单在读取期间改变时会停止检查。
- 摘要须同事先审核的值比对。原有 [switch_admit.checkpoint](../scripts/switch_admit.py) 仍要求索引。其旧计划只给索引摘要时会核验结构，无法识别等长数据替换。给源和目标同时提供 `source_shards_sha256` 和 `target_shards_sha256` 才能在该准入步骤检测这种替换。
- 这些检查不验证数值质量、模型来源、框架加载结果或部署资格。不得将生成的测试文件或真实权重提交到 Git。

从仓库根目录执行以下命令可复核本地反例。安装了 CPU PyTorch 和 Safetensors 时还会验证真实格式的单文件与分片都能匹配同一组缓冲区摘要。

~~~sh
python -B -m unittest discover -s tests/switch_extras -p 'switch_weight_files_cases.py' -v
~~~
