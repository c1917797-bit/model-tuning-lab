# 用独立原文构建 Ascend 筛选负载

[分组工具](../scripts/switch_ascend_cohort.py)根据目标模型的本地分词结果，给联合寻优的每个负载组分配原始请求。它不运行模型，不生成参考答案，也不改动[固定批 357 条原文](../benchmarks/query_rewrite/README.md)或原工单。

## 输入

- `target` 指向目标模型的本地目录。只读取配置、分词器及相关元数据，核对工单已绑定的配置和分词器摘要。支持普通分词器和共享 BOS/EOS 的 Qwen3.5 路径。
- `rows` 可传本地 UTF-8 JSONL 或原文列表。每行可以是 JSON 字符串，也可以是只含 `prompt` 或 `question` 的对象。可另带唯一的字符串或整数 `id`，省略时使用从 1 开始的物理行号。`answer` 只能缺省或为空字符串。输入应为希望交给引擎的完整文本，保留原始空白和换行。
- `case["workloads"]` 沿用[联合寻优](SWITCH_JOINT.md)的 `input_tokens`、`output_tokens`、`batch` 和 `weight`。输出上限至少为 2，批宽最多为 128。普通组按 `batch` 取样，已有到达流按逐组 `traffic.concurrency` 取样并核对负载摘要和时间序列。
- 可选 `metadata` 传目标模型的 `plan["preflight"]["tokens"]["new"]`，进一步核对目标分词器、版本及停止规则类型。

## 精确匹配

在仓库根目录运行下列命令。输出中含原始提示词，请使用私有目录，不要提交生成文件。

```bash
python -B -X utf8 scripts/switch_ascend_cohort.py \
  --target "$NEW_MODEL" --rows "$PRIVATE/independent.jsonl" \
  --case "$PRIVATE/case.json" --metadata "$PRIVATE/target-tokens.json" \
  --out "$PRIVATE/cohort.json"
```

默认严格匹配目标输入长度。工具禁用添加特殊 token，逐条检查分词和解码后的原文一致，拒绝填充、截断和有损转换。它拒绝直接使用正式 357 条文件，排除与其中原文完全相同的请求，对独立输入中重复的文本只保留首次出现。相同输入长度下各并发组按工单顺序取用不同请求，同一原文不会重复占位。输出还记录来源摘要、排除数量及每档实际长度。

原文不足或超出目标上下文时，程序抛出 `CohortShortage`，报告各长度所需数量、现有数量和可用上下文。不会用相近请求自动填补已冻结工单。命令行拒绝覆盖已有文件。

## 在冻结工单前发现可用长度

显式加 `--discover` 可从真实等长组中选择可行的输入长度。工具保持长短次序、不同长度档数、并发度、输出上限和权重不变。动态规划按每档请求数加权，最小化实际输入长度与目标长度的绝对偏差之和。每档须有足量不同原文，且输入加输出上限不超过模型和原生基线的上下文限制。某个目标长度在不同并发度下始终映射到同一实际长度。

只在建立到达流、参考、画像和报价前使用此模式。先检查 `selected_lengths` 中的 `requested`、`actual` 和 `slots`，确认实际长度仍能代表业务，再以返回的 `case` 建立后续绑定。已有正式工单或到达流请使用默认精确匹配。

## Python 交接

```python
from switch_ascend_cohort import build

cohort = build(target, rows, case=case, metadata=target_tokens)
screen_case = cohort["case"]
prompts = cohort["prompts"]
slots = cohort["slots"]
input_pins = cohort["input_pins"]
```

`prompts[i][j]` 对应 `slots[i][j]`，后者只有 `id`、`prompt_sha256`、`input_ids_sha256` 三个字段。`input_pins` 将原文 UTF-8 字节的 SHA-256 映射到分词 ID 序列的 `switch_trial.digest`。文件来源摘要按原始字节计算，列表输入按对象摘要计算。

授权后，目标原生引擎需独立产生真实输出。核对输入 ID 后，由参考采集流程把每个槽位的 `id`、`prompt_sha256` 和实际输出 token 序列的 `answer_sha256` 交给 [筛选器](../scripts/switch_ascend_screen.py)及[联合证据校验](../scripts/switch_joint_evidence.py)。该参考用于同一目标模型的优化前后比较，不能替代公开精度集或正式固定批验收。

专项测试使用本地可逆字节分词器和既有筛选夹具，执行 `python -B -X utf8 tests/switch_extras/switch_ascend_cohort_cases.py -v`。
