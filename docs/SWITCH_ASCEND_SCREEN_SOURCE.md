# 在上卡前准备独立筛选样本

`scripts/switch_ascend_screen_source.py` 只在本地读取公开数据和目标分词器，检查是否有足够的不同原文支持预定的输入长度与并发度。它不加载模型权重，不请求设备，不生成答案。训练题仅用于挑选短时筛选负载，无法证明业务流量代表性、模型精度或推理速度。

## 数据边界

候选来自 [OpenAI GSM8K 的训练分割](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl)。沿用 `switch_rewrite_quality` 校验过的 HYPIC 模板，只传入 `question` 字段。测试直接对照 `build_case` 生成的提示。保留每道题的完整文本、换行和标点，不拼接多题、补齐、重复或截断。标签不参与生成、分组和评分。

脚本在 `PINS` 中固定每份来源的 SHA-256。更换版本须复核原文件及留出集，不接受命令行临时改写摘要。正式评测原件仅用于排除交叉样本。

| 输入 | 用途 |
| --- | --- |
| `--gsm8k-train` | 7,473 条原始 JSONL，唯一候选来源 |
| `--gsm8k` | 排除 1,319 道正式测试题 |
| `--longbenchv2` | 排除 503 道原始 JSON 问题 |
| `--mmlu` | 读取 `data` 目录，排除 57 科的 14,042 道测试题和 285 个五样本示例 |
| `--humaneval` | 读取 `HumanEval.jsonl.gz` 中的 164 个提示，不执行代码或测试 |
| 仓内 `query_rewrite` | 排除 357 条原始 ChatML 及其中用户消息，继续留给正式性能验收 |

对题干和完整提示，使用 Unicode NFKC、大小写折叠和空白归一化后的相等性判断重叠。先排除留出集，再按原始物理顺序保留首个不同样本。此规则不覆盖语义改写。来源摘要与原始行号共同绑定样本 ID。原件和含原文的筛选文件留在仓外私有目录。

## 离线运行

先用已有联合搜索工单检查容量。也可以在冻结任何流量、参考或价格之前，使用下面的最小案例检查四档共用一个输入长度时的容量。最小案例仅用于统计，不能传给 `--out` 或原生参考入口。

```json
{
  "workloads": [
    {"input_tokens": 128, "output_tokens": 16, "batch": 1, "weight": 1},
    {"input_tokens": 128, "output_tokens": 16, "batch": 5, "weight": 1},
    {"input_tokens": 128, "output_tokens": 16, "batch": 8, "weight": 1},
    {"input_tokens": 128, "output_tokens": 16, "batch": 16, "weight": 1}
  ]
}
```

用本地变量指定文件。下列 Bash 命令从仓库根目录执行，`CASE` 为 JSON 文件，`TARGET` 为目标模型目录。

```bash
args=(--target "$TARGET" --case "$CASE" --gsm8k-train "$GSM_TRAIN"
      --gsm8k "$GSM_TEST" --longbenchv2 "$LONG_JSON"
      --mmlu "$MMLU_DATA" --humaneval "$HUMAN_GZ")
python -B scripts/switch_ascend_screen_source.py "${args[@]}" || {
    status=$?
    if [ "$status" -ne 3 ]; then exit "$status"; fi
    python -B scripts/switch_ascend_screen_source.py "${args[@]}" --discover
}
```

默认只输出无原文的统计。可用 `--metadata` 额外核对事先冻结的目标分词器身份。

- `available` 按目标分词器的实际输入长度统计全部候选。编码必须完整可逆。
- `requests` 按相同输入长度累计独立请求数。上下文上限取分词器配置与基线限制的较小值，再预留最大输出长度。`independent_widths` 中的每档长度清单单独计算，不能直接组合。本例四档合计需要 30 条同长度且互不重复的题目。
- `complete` 只表示全部槽位可同时分配。固定模式要求精确长度。仅在未冻结时可用 `--discover` 选择保持长度顺序且总偏差最小的可用组合。检查成功返回 0，若 `complete=false` 则所有 `actual` 留空，返回 3，禁止据此启动实测。输入错误、写入失败等其他错误同样不能继续。

## 冻结和接入

确认可用后，切换到完整、未计价的真实工单，再以相同的选点模式加 `--out "$PRIVATE_DIR/cohort.json"`。工单必须含 `hardware.devices`、完整的 `baseline`、`model` 和已冻结的 `checkpoints.target`。原生基线关闭 MTP 和前缀缓存，把 `chunked_prefill` 放在工单顶层。输出目录须为仓外已有的私有目录，在 Linux 上仅限当前用户访问。只有完整匹配才写新文件，已有文件不覆盖。

输出由 `switch_ascend_cohort.build` 生成，沿用 `switch-ascend-cohort/v1`。在受信环境独立保留标准输出中的 `screen_cohort_sha256`。它是完整对象的规范 JSON 摘要，与原始文件字节摘要及候选池 `source_sha256` 不同。也可以独立从固定原件、目标分词器和同一工单重建后计算。不要从待验文件自行计算期望值。

```python
import switch_ascend_references as refs
import switch_ascend_screen_source as source
from switch_trial import digest

# 在可信复核环境从原件重建，discover 与首次选点一致。
pin = digest(source.build(target, paths, case=original_case, discover=discover))
contract = refs.prepare(
    target, cohort, image=image, archive_sha256=package_pin,
    hardware_sha256=hardware_pin, expected_screen_sha256=pin,
)
```

`paths` 使用 `gsm8k_train`、`gsm8k`、`longbenchv2`、`mmlu` 和 `humaneval` 五个键。单独获批后，按[原生参考流程](SWITCH_ASCEND_REFERENCES.md)调用 `refs.run` 时同样传入 `expected_screen_sha256=pin`。执行 `refs.bind` 时使用独立留存的采集结果摘要，合同会再次校验整份筛选数据。将绑定后的 `references` 和 `cohort["prompts"]` 交给[宿主](SWITCH_ASCEND_HOST.md)。普通独立原文沿用旧入口。筛选不替代 357 条业务固定 Batch 和在线并发两组独立测试。

## 复现反例

### 双端分词器实测

以本页最小案例和固定来源运行 CPU 检查。GSM8K 训练题共 7,473 条，按上述规则匹配四套留出题、MMLU 开发题及 357 条业务原文和其中的用户消息，重叠与重复均为零。Tokenizers 0.22.2 在 Qwen3.8 27B 目标端得到 146 种输入长度，范围为 54 至 253。共有 69 种长度各自能提供至少 30 条不同原文，不能据此推断区间内每个长度都足够。

| 输入 token | 64 | 96 | 112 | 120 | 128 | 136 | 144 | 160 | 192 | 224 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 不同原文数 | 5 | 159 | 101 | 61 | 43 | 34 | 19 | 6 | 1 | 0 | 0 |

128 token 原文中按原始顺序选取 30 条，依次分配 1、5、8、16 个槽，无重复或填充。Qwen3.6 27B 旧端逐条重编码，30 条输入 ID 摘要全部相同且原文精确回解。最小案例的筛选摘要为 `07237803066acd7d3270885e6d4b5004427b9aa61ab5331a700bea39605119e0`。只有更换为含完整模型、硬件和配置的实际工单并重新冻结后才可用于[短测校准](SWITCH_ASCEND_CALIBRATION.md)。长请求需要额外独立原文，不允许把这些短题重复、拼接或填充到目标长度。

### 本地测试

```bash
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_screen_source_cases.py' -v
```

测试使用合成 CSV、JSON 和可逆字节分词器，覆盖来源漂移、留出集重叠、答案泄漏、缺少独立槽位、超出上下文、错误替换长度和覆盖已有文件。它们不提供真实模型可用长度或设备测量。
