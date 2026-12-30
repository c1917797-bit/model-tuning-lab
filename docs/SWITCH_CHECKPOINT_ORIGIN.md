# 用独立清单复核本地模型

[核对工具](../scripts/switch_checkpoint_origin.py)复用[双模型接入](SWITCH_CHECKPOINT.md)在本次进程中读出的完整权重摘要。每端分别提供 ModelScope 文件清单的原始字节和独立记录的 SHA-256。不要从待核对文件本身生成预期摘要。清单、权重和未脱敏报告留在工作树外。

下面的代码可接在 `switch_pair_intake.intake` 之后。`pair` 是本次返回值，`listings` 和 `pins` 用 `source`、`target` 分别索引两端的私有清单路径和独立摘要。

~~~python
from pathlib import Path
from switch_checkpoint_origin import compare

reports = {
    side: compare(pair["manifests"][side], Path(listings[side]).read_bytes(),
                  expected_sha256=pins[side])
    for side in ("source", "target")
}
for side, report in reports.items():
    print(side, report["status"], report["shards_match"], report["changed"],
          report["missing_local"], report["extra_local"])
~~~

仅支持成功响应中的平铺普通文件清单。清单字节变化、重复键、重名、路径别名、子目录、缺少文件摘要或格式异常都会抛出 `ValueError`。比较函数不再打开权重。再次派发仍须按现有流程从模型目录复核。

| 项目 | 判读 |
|---|---|
| 权重 | `shards_match` 比较所有 safetensors 分片数及文件名与 SHA-256 排序后的整体摘要。改名、增删或替换都会导致整组失败。原清单未保留逐片摘要，失败时不猜测具体损坏文件，整组不计入 `matched_files`。 |
| 索引和元数据 | 核对实际存在的 `model.safetensors.index.json`、`config.json`、分词器、聊天模板、词表、生成配置和处理器文件。单文件无索引时不使用内部合成索引摘要。相对发布清单，`missing_local` 表示本地缺少，`extra_local` 表示本地多出，`changed` 表示同名文件内容变化。 |
| 范围以外 | `configuration.json`、许可证、README、校验说明等未纳入模型内容对比。只有清单中的格式和路径会被校验。 |

若旧模型的 `chat_template.jinja` 与 `tokenizer_config.json` 同时发生变化，即便全部权重相同也会得到 `mismatch`。应保留原目录，重新寻找安装时对应的清单，复核提示词渲染、分词与停止条件。每行 `Revision` 说明该文件的修订记录，同一快照允许不同取值。`match` 只说明上述内容与给定清单一致。模型名称、发行版本、精度以及设备使用权限均需另行核验。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_checkpoint_origin_cases.py'
~~~
