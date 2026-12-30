# 四套公开精度诊断

[公开集协调器](../scripts/switch_ascend_public_quality.py)复用[同步引擎采集器](../scripts/switch_cycle_quality.py)和原有配对评分。完整比较旧模型最优配置、新模型原生和新模型优化三个运行臂，每个数据集每臂独立生成三轮。四套全部可用时共 36 次整集生成。业务集没有参考答案时只用于性能测试，公开集成绩单独保留。

| 数据集键 | 输入 | 评分 |
|---|---|---|
| `mmlu` | [原始 MMLU](../scripts/switch_ascend_eval.py) 的 dev 与 test，目录或官方 tar。按 57 科完整覆盖，固定开发集五例，不加聊天模板 | 原题前缀续写一个 token，去掉首尾空白后精确匹配 A 到 D 单字母。按科目和全量统计。分数与四选项对数概率口径分开 |
| `gsm8k` | 原始测试 JSONL，保留题面与带 `####` 的参考答案 | 仓内固定 HYPIC 构题与评分，保留 `Question` 字符串停止规则 |
| `humaneval` | 原始 HumanEval JSONL 或压缩包，164 题。仅把原始代码前缀送入模型，不加聊天模板 | 单次生成的 pass@1。三个独立轮次分别报告。每次隔离判题独立授权，超时计失败 |
| `longbenchv2` | 原始 JSON 数组，保留上下文、选项、难度及长度 | 固定 HYPIC 构题与评分，除总体外另审长度和难度分组 |

## 冻结和采集

宿主在与固定批完全相同的模型、运行时、模板及硬件身份下，从四份原件重建最终旧最优对比观察。先核对公开来源与文件版本。以下变量由已获授权的宿主提供。代码不下载题集、申请设备或替用户批复。

~~~python
import switch_ascend_public_quality as public
import switch_cycle_quality as quality

request = public.prepare(
    paths, environment_sha256=environment_pin, model_roots=dict(source=old, target=new),
    thinking=False,
)
contract = public.freeze(plan, observation, request, sandbox=judge)
request["contract_sha256"] = independently_reviewed_contract_digest
activate = quality.bind(open_quality, audit=private_archive, timeout_s=timeout_s)
result = public.collect(
    plan, observation, request,
    activate=activate, authorize=approve_public_request, sandbox=judge,
)
~~~

### 跨模型模板核对

在仓库根执行 `python -B -I -S scripts/switch_ascend_templates.py OLD NEW`。此步仅读取本地元数据。目标模型的原生和优化臂共享一个模板摘要，旧最优臂按自己的真实模板计算。三臂映射整体写入公开集合同，运行时各自核实。仍可对确实共享模板的旧流程使用单个 `template_sha256`。若同一模型的内嵌模板与独立文件冲突，或授权后文件有漂移，停止执行并重新审核。

本轮对 Qwen3.6 27B 和 Qwen3.8 27B 的真实制品只读检查得到 `same_stop_ids=true`、`shared_template=false`，三臂模板映射摘要为 `17bcde574d8a5e52409319e156fc022326aee234d57d3c5e967d72c7c53e906f`。模板文件不同，必须按模型绑定并核对实际生成输入。

### 无卡输入实测与复现

使用两份原始分词器、Tokenizers 0.22.2 和 Jinja 3.1.6，在 CPU 上复用仓内构题、模板渲染和回解逻辑。目标模板原先因 `generation` 标签解析失败，修复后下列三个题集的两个模型各自编码，输入 ID 摘要逐套相同，原题保留且逐题精确回解。两端配置的位置上限均为 262,144。下列数字按关闭思考、未启用 MTP 计算。

| 题集 | 题数 | 输入 token 合计 | 最长输入 | 预留输出 | 最小上下文 | 2,048 超限题数 |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K | 1,319 | 151,620 | 242 | 1,024 | 1,266 | 0 |
| MMLU 五样本 | 14,042 | 9,980,426 | 3,138 | 1 | 3,139 | 375 |
| HumanEval 原始代码前缀 | 164 | 23,266 | 407 | 1,024 | 1,431 | 0 |

LongBench-v2 全部 503 题的 CPU 检查单独记录。两端实际分词器恢复声明的尾部词表后序列化结果相同。逐题分别渲染，仅在两端渲染文本相同时复用编码结果。输入共 135,184,437 个 token，最长 4,523,487，加 1,024 输出后需要 4,524,511。上下文为 32,768、65,536、131,072、262,144 时，分别有 395、323、206、100 题超限。在原生上限处，短、中、长三个分组分别有 1、12、87 题超限，仅凭长度分组无法判断单题是否可运行。

另有 24 题未通过输入一致性检查，可能与超限题重叠。两类计数不能相加。复核全部 503 题时，两端模板渲染文本相同且完整包含原题。两端分词器的 NFC 规范化均改变了 24 题的字符序列，与回解告警总数一致。仅凭合计数无法证明出错行完全重合。该套保留待验，不删题、不截断、不预先改写 Unicode。用 `error_rows` 查看每类问题在原件中的行号，首题为 1。出现问题时命令输出统计并返回退出码 2。单套输入受阻时按[整套排队](SWITCH_ASCEND_QUALITY_QUEUE.md)独立检查其余题集。

复现时将模型目录和题集原件作为本地路径传入[输入检查器](../scripts/switch_ascend_input_survey.py)。它使用[固定的来源摘要](../scripts/switch_ascend_screen_source.py)，无需已有的报价或评分沙箱。可按需省略数据集参数。LongBench-v2 按原文件顺序流式解析，读取到文件末尾并校验摘要才输出统计。

~~~sh
python -B -X utf8 scripts/switch_ascend_input_survey.py OLD NEW --gsm8k TEST.jsonl --mmlu MMLU_DATA --humaneval HumanEval.jsonl.gz --longbenchv2 data.json
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_input_survey_cases.py' -v
~~~

检查各模型的 `errors`、`over_limit` 和按原题顺序计算的 `input_blocks_sha256`。这些统计仅说明输入长度和一致性。实际 MTP 宽度需另加，显存和时限仍需[逐候选预检](SWITCH_ASCEND_CONTEXT.md)。未进行模型推理、精度评分或代码执行。HumanEval 正式判题仍需独立授权的隔离环境。

新流程为每组逐轮记录渲染后文本摘要、实际输入 ID 的逐字回解结果和原题是否完整保留。MMLU 和 HumanEval 还要核对渲染前后原题完全一致。只有双方三轮全部相同时，`text_diagnostic` 才提供文本层面的对照。无法核实则为 `inconclusive`。已核实的文本退化会拦截候选。跨分词器的文本对照不会获得正式同分词器通过标志，不能据此比较 token 速率或替代业务精度。

`paths` 使用表中的四个键。缺文件时只冻结现有完整题集，待验项见 `pending`。确认覆盖清单和 SHA-256，尤其应确认 GSM8K 和 LongBench-v2 属于预定测试版本。采集器只对所冻结文件内的全部题目负责。禁止删题、改题或将子集分数标成全量分数。采集后发现题目、环境、模板、采样或原件漂移，拒绝给出该合同下的判断。

审批回调接收 `action=quality`、`purpose=public_diagnostic`，以及合同、计划、观察、隔离环境和待测集合的标识。宿主还要捆绑当前审查、预算和任务再调用调度方。仅在批准后返回原请求的摘要。缺授权、摘要或激活器时不会生成。原始输入输出、模型回答、测试及判题原件一律在仓外保存。

## 判题和验收边界

- 使用 [RunscSandbox 或 TrustedJudge](../scripts/switch_ascend_eval.py) 执行独立隔离的 HumanEval 判题。单独审核镜像和隔离策略。所有推理运行臂释放后才向判题器提交预测，逐题保留请求、隔离和结果摘要。禁止在宿主直接执行候选代码。
- `judge=None` 时 HumanEval 标为 `missing_sandbox`，其余有标签的集合继续。运行中隔离证明不可得时标记 `sandbox_unavailable`。不能以静态检查、代码相似度或空值替代测试结果。
- `default_gates` 对总体和每个分组设置零准确率损失及零截断率上升容限，沿用[三轮配对规则](../scripts/switch_quality_pairs.py)。如需调整，在冻结前以 `gates` 提供有依据的阈值。原生对旧最优的变化单列，新优化同时与新原生和旧最优比较。分词器口径不可比时保留不确定。
- `quality.datasets` 给出题数、指标名、各臂逐轮分数和判断。`comparisons` 保留配对详情。四套原件在正式可比的引擎条件下都满足门槛，才可获得 `public_quality_pass=True`，仅供候选审核。合成夹具或缺集始终无法取得此标识。独立的 `business_pending=True`、`passed=False` 和 `deployment_permitted=False` 保留业务待验与禁止部署边界。
- [本地测试](../tests/switch_extras/switch_ascend_public_quality_cases.py)使用微型合成题、同步引擎夹具和隔离判题替身检查控制流，覆盖 18、27、36 次调用、退化、缺授权、身份漂移和释放顺序。测试未执行任何模型生成的程序，也未给真实模型评分。
