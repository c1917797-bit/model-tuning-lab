# MMLU 与 HumanEval 本地评估

[原题读取与计分](../scripts/switch_ascend_eval.py)供[公开集质量流程](../scripts/switch_ascend_public_quality.py)调用。性能基准仍使用指定的 query_rewrite 四档协议。公开集准确率不能替代独立的业务质量验收。

## 原题与预检

只加载已有的本地原件。示例在仓库根执行，模块搜索路径包含 `scripts`。读取、构建提示词和计算摘要都不会启动模型或执行答案。

~~~python
from switch_ascend_eval import build_case, dataset_sha256, load

mmlu_pin = dataset_sha256("mmlu", mmlu_path)
human_pin = dataset_sha256("humaneval", human_path)
mmlu = load("mmlu", mmlu_path, expected_sha256=mmlu_pin)
human = load("humaneval", human_path, expected_sha256=human_pin)
prompt, expected = build_case("mmlu", mmlu[0])
prefix, tests_pin = build_case("humaneval", human[0])
~~~

实际评测前应独立审核并保留来源摘要，运行时传入已批准的值。上例中的本地计算只用于首次准备。文件摘要为原始字节的 SHA-256。目录摘要覆盖按路径排序的 `test` 与 `dev` 相对文件名及各自 SHA-256。路径列表序列化使用仓内 `switch_trial.digest`。同一数据转成目录后必须重新冻结来源。

### MMLU

- 支持官方 tar、tar.gz、含 `data/test` 和 `data/dev` 的根目录、`data` 目录或 `data/test` 目录。直接读取 tar 成员，不解包到磁盘。每份 CSV 按无表头的题目、四个选项和答案读取。
- 默认要求完整 57 科、14,042 道测试题和每科 5 道示例。按科目名排序后保留文件行序。每条样本用科目和零起始行号标识，科目作为分组键。测试答案不出现在问题后缀中。
- 使用与科目相符的英文题头及五个 dev 示例，测试提示词以 `Answer:` 结束。在生成式评估下，`score("mmlu", rows, answers)` 只接受去除首尾空白后完全匹配的单个大写字母。保留所有拒答、歧义回答和错误样本。返回每科准确率和逐题加权总准确率。
- 若已独立记录每题 A、B、C、D 四项真实对数概率，`score_choices(rows, logprobs)` 取最大概率选项，平局按 A 至 D 顺序。严格字母生成准确率和对数概率选择准确率分开报告。不得把缺失的概率补成零。
- 单科 CSV 用 `load("mmlu", csv_path, shots=0, complete=False)` 做诊断。任何子集、示例数变化或输出协议变化均不沿用完整五样例合同。

### HumanEval

- 支持官方 `HumanEval.jsonl.gz` 或原始 JSONL。要求完整且无重复的 `HumanEval/0` 到 `HumanEval/163`。保留文件顺序、代码前缀的原始缩进和换行。舍弃参考实现，不能把测试或参考实现交给生成器。
- 每题每轮只取一次代码续写，保留原始输出。隔离判题器按代码前缀、续写、原题测试和 `check(entry_point)` 运行。测试全通过记为正确，断言失败、语法错误与题目超时记为错误。单轮 pass@1 等于通过题数除以 164。三次重复分别评分，不挑最佳答案，不将多轮合成 pass@k。
- 未绑定隔离判题器时，`score("humaneval", ...)` 抛出 `SandboxUnavailable`。授权拒绝、隔离失败、基础设施超时、回执缺失或重复时同样不能生成有效分数。不能用文本重合率、静态分析或参考答案比较代替执行测试。

## 隔离与授权

只有在判题程序、运行环境、数据去向和每题请求均获独立批准后才能调用执行路径。授权器收到任务 ID、题目和补全摘要、测试摘要、随机样本 ID 及判题环境摘要。核实后才返回请求摘要。直接回显摘要只供测试。

1. `RunscSandbox(image=approved_image, authorize=approve)` 限制为本机 Docker 套接字和预装、以 SHA-256 锁定的 Python 镜像，强制使用 gVisor 的 `runsc`，不得自动拉取镜像。使用无网络、无宿主挂载、只读根文件系统、非特权用户、禁用新增权限和能力、内存及进程限制。默认每题 3 秒，独立容器。宿主只发送原题与候选原文，核对本次回执与退出状态。无对应运行时则待验，不回退到默认容器或宿主 Python。
2. `TrustedJudge(identity=policy, evaluate=isolated_service, authorize=approve)` 对接既有、已审核的独立隔离服务。身份中注明 `runner_sha256`、`policy_sha256`、`isolated=True`、`network=False`、`writable_host=False` 及 `timeout_s`。服务负责真正隔离与私有证据归档。返回 `request_sha256`、`isolation_sha256`、`evidence_sha256` 及 `status`。状态仅限 `passed`、`failed`、`timed_out`。摘要绑定不能独自证明部署环境可信，必须事先检查实际隔离措施和原始证据。

## 验证边界

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p switch_ascend_eval_cases.py -v
~~~

[离线测试](../tests/switch_extras/switch_ascend_eval_cases.py)使用 57 科、14,042 题及 164 题规模的合成文件，检查目录与压缩包读取、提示词、标签隔离、统计、缺项与判题授权。容器调用和服务回执均由测试替身提供，未运行任何生成代码或模型，不能据此认定现场隔离或模型精度通过。
