# 固定批换模后的独立质量复核

这条流程用**同一个新模型**的原生版 `new_native` 和优化版 `new_optimized` 做三轮同题对照，检查是否应暂缓再次选择该计划。两臂须有相同的模型和分词器身份。即使[固定批报告](SWITCH_REWRITE_HISTORY.md)已经比较了 `old_best`，这里仍只复核新模型内的优化。不同代模型的质量需要另行评估。

三个命令都只读取本地材料。**不允许据此启动服务、申请设备、上卡或部署。** 质量数据集、回答、原始日志、协议、回放包、审核材料和含历史的报价册均须保留在仓外私有位置，不得提交或发布。以下命令从仓库根目录执行，用私有路径替换文件名，用独立保存的摘要替换大写占位符。输出文件须尚不存在。

## 1. 在评分前冻结协议

准备[预检](SWITCH_REWRITE_PREFLIGHT.md)后的 `checked.json` 和同一计划经 `joint rewrite report --history-out` 导出的 `observation.json`。观察记录须来自当前历史脚本，包含任务时钟和最后释放时刻。`offline_engine` 要求引擎输入已经核实。`fixture` 仅用于合成流程测试，不能与实际引擎记录混用。`cpu_diagnostic` 不适用。

`spec.json` 顶层只有下列四个字段。摘要统一使用非全零的 64 位小写十六进制。

| 字段 | 冻结内容 |
|---|---|
| `environment_sha256` | 两臂共用的环境清单摘要。审核方另核对镜像、框架、驱动、并行拓扑和绑定 |
| `template_sha256` | 两臂共用的有效模板和预处理约定摘要 |
| `generation` | 下列完整生成配置，两臂、三轮、三套数据一致 |
| `datasets` | 必须且仅含 `gsm8k`、`longbenchv2`、`business` 三个键 |

~~~json
{"enable_thinking":false,"max_output_tokens":1024,"temperature":0,"seed":0,"ignore_eos":false,"stop":{"gsm8k":["Question"],"longbenchv2":[],"business":[]},"stream":false,"concurrency":32,"repetitions":3}
~~~

另一种允许的配置同时改为 `enable_thinking=true` 和 `max_output_tokens=2048`，思考与最终答案共用上限。两种配置均允许自然结束。并发 32 是独立质量协议，与性能测试的固定 Batch 1、5、8、16 分开。

每个 `datasets[名称]` 恰含 `dataset_sha256`、正整数 `count`、`gates`。三份带标签数据的**文件原始字节**摘要必须互异，且不能使用固定批性能语料的摘要。按原始顺序读取 UTF-8 文件，JSON 不得有重复键。

| 名称 | 文件与评分约定 | 身份与类别 |
|---|---|---|
| `gsm8k` | JSONL，每行有非空 `question`、`answer`，答案恰有一个由四个井号和一个空格组成的分隔符。使用固定 HYPIC 构题和评分 | `_id`，缺省为从 0 开始的行序号字符串。类别固定为 `all` |
| `longbenchv2` | JSON 数组，每项含 `context`、`question`、`choice_A` 至 `choice_D`，`answer` 为 A 至 D 中一项。使用相同版本 HYPIC | `_id`，缺省同上。按 `length` 和 `difficulty` 分别统计 |
| `business` | JSONL，每行仅含 `id`、`question`、`answer`、`category`。使用原问题，回答与标签分别去首尾空白后逐字比较 | `id` 与 `category`。该规则只适用于已声明的精确匹配任务 |

身份可为整数或非空字符串，不能重复。`gates` 含 `overall` 和 `categories`。LongBench-v2 还须提供 `difficulty`，分别在 `categories` 列出每个长度档、在 `difficulty` 列出每个难度档。总项和每个分类都必须填一对整数 `accuracy_bp`、`truncation_bp`，各在 0 至 10000 之间。类别名无首尾空白，集合须与数据完全一致。事前声明业务容差，不能根据候选结果倒推。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite quality-freeze checked.json observation.json spec.json --dataset gsm8k gsm8k.jsonl --dataset longbenchv2 longbenchv2.json --dataset business labelled.jsonl --out contract.json
~~~

将命令打印的 `contract_sha256` 在评分前通过独立渠道固定。输出的 `switch-quality-plan/v1` 绑定计划、观察记录、两臂配置、脚本、评分器、数据和逐题顺序。每题的 `id` 为 `digest([数据集名, 原身份])`，提示与参考答案按构题后的文本计算摘要。直接使用协议中对应的逐题字段，勿将原始题号当作摘要。

## 2. 核对私有原始明细

按[质量实验契约](../.agents/skills/ascend-model-quality-evaluation/references/quality-test-contract.md)保存每次运行的原件。以下为 `--evidence execution.json` 的**完整字段结构**。除数据集与两臂的固定名称外，各层均不能增删字段。

| 层级 | 必需字段与要求 |
|---|---|
| 顶层 | `contract_sha256`、`evaluated_on`、`arms`。评估日期采用 `YYYY-MM-DD`，不能晚于今天。`arms` 只含 `new_native`、`new_optimized` |
| 每臂配置 | `arm_sha256`、`settings_sha256` 取自协议对应臂，`environment_sha256`、`template_sha256`、`generation` 与协议一致 |
| 每臂时间与凭证 | `clock_sha256`、`start_ns`、`end_ns`、`lease_sha256`、`service_sha256`、`release_sha256`、`canary_sha256`、`rank_proofs` 和 `datasets`，与配置字段处于同一层 |
| 每臂的 `datasets` | 三个数据集名称各对应一个数组。按顺序给出完整三轮，每轮仅有整数 `round`（1、2、3）、`run_sha256`、`raw_sha256` 和 `rows`，共 18 个独立轮次 |
| 每轮的 `rows` | 依协议顺序逐题给出 `id`、`prompt_sha256`、`reference_sha256`、`ok`、`response_text`、`response_sha256`、`prediction_sha256`、`correct`、`input_tokens`、`output_tokens`、`finish_reason` |

两臂须分别使用新服务和独立凭证。使用与观察记录相同的 `clock_sha256`，整型单调纳秒须满足
`observation.released_ns < 原生开始 < 原生结束 < 优化开始 < 优化结束`。租约、服务、释放、短样本验证、各 Rank 和每次运行的凭证均须独立，不得复用性能测试或另一臂的凭证。`rank_proofs` 按 Rank 逐一提供摘要，长度等于该臂的 `devices`。脚本检查数量、身份去重与时序。每个 Rank 的实际开关、生效配置、短样本一致性、新服务生命周期和时钟来源仍需审核方查看原件。

每题 `ok` 必须为 `true`。输入、输出 token 数均为正整数，同题在两版各三轮的输入 token 数必须一致，输出不超过冻结上限。结束原因仅接受 `stop` 或 `length`，后者须达到上限并记为截断。缺题、失败、错序或重算结果不一致都会中止复核，不能把失败题删去、补成错题或当作质量退化。

### 摘要如何生成

- 文件用 `hashlib.sha256(path.read_bytes()).hexdigest()`。响应摘要使用 [`text_pin(response_text)`](../scripts/switch_rewrite_quality.py)，即完整文本 UTF-8 字节的 SHA-256。预测摘要对评分器实际抽取的答案使用同一函数，`correct` 是评分器的布尔结果。
- JSON 对象用 [`switch_trial.digest`](../scripts/switch_trial.py)。每轮 `raw_sha256 = digest(rows)`，其中 `rows` 是含回答全文的有序数组。协议、观察记录、回放包与审核对象的摘要均按对象计算。环境、模板和运行身份应按可信采集方约定从独立原件取得，不能用任意标签代替。
- 例示如何本地重算协议对象摘要以核对独立留存值。事后重算不能证明协议何时冻结。

~~~sh
python -B -X utf8 -c "import sys; sys.path.insert(0,'scripts'); from pathlib import Path; from switch_query_rewrite import _load; from switch_trial import digest; print(digest(_load(Path('contract.json'))))"
~~~

## 3. 重算评分并解释结论

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite quality-replay checked.json observation.json contract.json --contract-sha256 CONTRACT_SHA256 --dataset gsm8k gsm8k.jsonl --dataset longbenchv2 longbenchv2.json --dataset business labelled.jsonl --evidence execution.json --out replay.json
~~~

回放从原件重建协议，核对固定 HYPIC 源码并重算每题预测、正确性与截断。输出的 `switch-quality-replay/v1` 将原始行缩为题目摘要及两个布尔值，保留原始轮次摘要。同一数据集的两臂和三轮可以输出相同答案。相同原始明细摘要必须对应完全一致的逐题评分。压缩结果不能还原原始回答，审核方仍须保存并独立回放私有原件。

按[三轮配对规则](SWITCH_QUALITY_PAIRS.md)查看各数据集的 `overall`、`categories`、`rounds` 和 `reasons`。比较三轮平均准确率下降或截断率上升，1 个百分点等于 100 基点。

| 结论 | 解释 |
|---|---|
| `regression` | 任一项同时严格超过容差和本项基线三轮极差。总分提升不能抵消关键类别退化 |
| `inconclusive` | 没有明确退化，但至少一项超容差且仍在基线极差内。保留不确定性 |
| `within_limits` | 各项均在预声明容差内。仅表示本协议下未见超限，不能证明绝对无损 |

只有明确退化才打印 `quality_rejection_sha256`，其值等于完整回放对象的 `replay_sha256`。三种结论均不授予服务实测、质量通过或部署资格。

## 4. 由独立审核决定是否暂缓相同计划

审核人核对原件和重放后，按[历史审核流程](SWITCH_REWRITE_HISTORY.md)提供 `review.json` 及独立固定的 `REVIEW_SHA256`。要凭质量退化暂缓计划，填写 `observation_sha256`、`reviewer_sha256`、`disposition="defer"`，将 `quality_rejection_sha256` 设为该回放对象摘要。采用[日期留出](SWITCH_REWRITE_CUTOFF.md)时同时填入 `observed_on` 和 `reviewed_on`，满足 `observed_on ≤ evaluated_on ≤ reviewed_on`，审核日须早于留出日。无独立质量否决时该摘要填 `null`，省略对应的 `--quality`。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite reserves --entry checked.json price.json --entry other-checked.json other-price.json --history observation.json review.json REVIEW_SHA256 --quality replay.json --out reserves.json
~~~

每份质量否决单独传一次 `--quality`，按对象摘要与审核记录匹配。导入时从压缩后的逐题布尔值重新计算三份统计结果，检查执行指纹与摘要，拒绝无明确退化的否决包。此时没有回答全文，原始评分仍须通过第 3 步核实。查看 `recall.records` 中的 `quality_failures` 定位受影响的数据集与分项。仅 `defer` 且完整计划摘要一致才暂缓该计划。`retain` 保留记录，不提高候选分数。回放包和审核摘要不能替代外部身份认证。该流程只影响离线候选选择。

本地合成测试命令如下。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_quality_cases.py' -v
python -B -X utf8 tests/switch_extras/switch_quality_pairs_cases.py -v
~~~
