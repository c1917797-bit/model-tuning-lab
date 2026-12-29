# Query Rewrite 原始 ChatML 分词预检

[预检函数](../scripts/switch_rewrite_tokenizer.py)用于固定批测试前，分别检查新旧模型能否按仓库的[原始请求约定](../benchmarks/query_rewrite/README.md)编码输入。它只需要可信本地目录中的模型配置和分词器文件。全程不加载权重、不执行目录中的 Python 或 Jinja、不请求远端资源。

## 调用和结果

在仓库根目录让 Python 能导入 `scripts` 下的模块，传入本地路径和已按物理行顺序读取的请求映射。

~~~python
from pathlib import Path
import switch_query_rewrite as benchmark
import switch_rewrite_tokenizer as tokenizer

prompts = benchmark.corpus()
result = tokenizer.inspect(Path(local_folder), prompts)
for key, row in result["requests"].items():
    assert row["input_tokens"] > 0
~~~

`inspect(folder, prompts)` 按传入顺序核对每个非零 SHA-256 请求键。调试时可传子集。正式协议须保留全部 357 个键和原有顺序，不能将重复问题去重。异常按请求序号从 1 起定位，序号只有在原顺序完整时才等于物理行号。错误不回显请求，结果不包含文本或原始 token ID。

| `switch-rewrite-tokenizer/v1` 字段 | 复核口径 |
|---|---|
| `config_sha256` | 原始 `config.json` 文件字节 |
| `tokenizer_bundle_sha256` | 与 [switch_checkpoint.inventory](../scripts/switch_checkpoint.py) 一致的文件摘要映射和两组特殊 ID 的联合摘要 |
| `tokenizer_json_sha256`、`tokenizers_version` | 快速分词器文件字节摘要和实际运行库版本 |
| `vocab_size`、`max_position_embeddings` | 文本模型配置中的词表上界和上下文上限 |
| `request_order_sha256` | `switch_trial.digest(list(prompts))`，保留顺序 |
| `requests[key].prompt_sha256` | 原始 question 字符串 UTF-8 字节的 SHA-256 |
| `requests[key].input_tokens`、`input_ids_sha256` | 未截断、未补位的长度和 `switch_trial.digest(ids)` |

长度相同不能代替 ID 摘要比较。输入超过上下文上限时仍返回真实长度，容量检查应结合预留输出、调度上限和并发分别判断。此函数不签发权重或服务证明，`weights_verified` 和 `service_evidence` 固定为假。

## 会拦截的情况

1. 复用仓库配置解析和 checkpoint 目录、文件、词表核验。要求支持的 Qwen 配置、`tokenizer.json` 和 `tokenizer_config.json`。拒绝链接、重复 JSON 键、未登记的分词器旁路文件、远端代码映射、冲突或越界的 ID、仅在旁路文件出现的词条，以及编码前后发生变化的文件。配置和分词器摘要分开绑定。单独替换模板文件即使不改变本轮输出，也会改变文件集合身份。
2. 只从已检查的 JSON 构建本机 `tokenizers.Tokenizer`。只支持确定性 BPE，拒绝启用截断、填充、隐式 BOS/EOS 或特殊 token 后处理的配置。明确传入 `add_special_tokens=False`，仍须检查溢出片段、补位和隐式插入。
3. 本语料的 system 之后是交替出现的 user 和 assistant，最后止于 `<|im_start|>assistant`。相邻消息的 `<|im_end|><|im_start|>` 中间没有额外换行。角色与正文间不强制添加分隔符，历史 assistant 内容允许为空。预检不重新套用聊天模板。此检查的角色前缀约定限定于这份语料。
4. 两个 ChatML 标记必须分别对应单个特殊 token，实际 ID 及字符位置逐项等于原文位置。结束标记须是已声明的停止 token。禁止隐式空白吞并、未知词、额外保留 ID 和错误别名。最后保留特殊标记解码，逐字节比较 UTF-8。能完整解码的分词器仍有可能把边界拆成十几个普通 token，因而必须同时检查单标记与可逆性。

## 本地反例和复现

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_tokenizer_cases.py' -v
~~~

[测试模块](../tests/switch_extras/switch_rewrite_tokenizer_cases.py)中的 `make_bundle(path)` 仅用于新建的临时测试目录。它写入小型 Qwen3 结构配置与自建的 259 项可逆 ByteLevel 词表，无权重。缺少本地 `tokenizers` 时对应测试跳过。

本机 `tokenizers 0.22.2` 上，去掉一个特殊标记后，起始标记被拆为 12 个普通 token，解码仍能复原字符串。另一个反例在关闭特殊 token 添加时仍被分词器自带的截断规则裁短。两种情况均被拦截。

测试词表对仓库 357 行逐一检查得到 335 种不同的输入 ID 序列，每行长度在 7,844 到 15,324 之间，均与独立的 UTF-8 字节计数一致。该范围仅描述自建测试词表。正式 Qwen 输入长度、显存需求与实测吞吐仍需使用实际对应的模型和分词器核验。
