# 自动采集三臂质量原件

[采集器](../scripts/switch_cycle_quality.py)接在四份固定批性能原件和租约总账核对完成之后。由上层先复核性能门槛，传入同一计划的最终 `observation`。只有独立授权的可信引擎适配器可以启动质量服务。模块不从文件加载可执行代码，不申请设备或部署。

## 冻结独立标签

按[固定批质量合同](SWITCH_REWRITE_QUALITY.md)准备 `spec` 和本地 `paths`。三份标签是 GSM8K、LongBench-v2 和有精确参考答案的业务集。固定批性能语料没有独立标签，不参与评分。业务敏感分类缺省为 `["sensitive"]`，可按实际分类事前指定。合同绑定最终性能观察、三个运行臂、环境、模板、采样、评分器、每道题顺序和全部分项容差。

~~~python
import switch_cycle_quality as quality
from switch_trial import digest

request = dict(spec=spec, paths=paths, sensitive_categories=["sensitive"])
contract = quality.freeze(plan, observation, request)
pin = digest(contract)
~~~

在生成前将合同与 `pin` 交独立审核并保存在仓外。执行时使用审核方留存的摘要。缺标签、缺固定摘要或缺引擎时返回 `quality.status == "missing"` 与原因，`evidence` 为空。文件摘要、题目、设置或服务身份矛盾时直接拒绝。

~~~python
request["contract_sha256"] = reviewed_pin
result = quality.collect(plan, observation, request, activate=trusted_activate)
if result["evidence"] is not None:
    doc["quality"] = result["evidence"]
    doc.pop("freeze_quality", None)
~~~

## 直接接入已授权的同步引擎

~~~python
trusted_activate = quality.bind(factory, audit=save_private_run, timeout_s=3600)
result = quality.collect(plan, observation, request, activate=trusted_activate)
~~~

`factory(name, arm_spec, binding)` 为每个运行臂独立创建上下文，提供
`(active, engine, sampling_factory, tokenizer, stop_ids)`。它负责取得授权、加载独立核查过的模型和分词器、记录生效配置和释放原件。`active` 字段见下节。`engine` 必须为该臂独占的同步引擎，提供 `add_request`、`step`、`abort_request`、`has_unfinished_requests`。采样器使用原生累积输出、单候选、自然停止，分词器提供 `apply_chat_template`、`encode`、`decode`。显式停止 ID 要与运行臂一致。不能传入 CPU 或合成引擎获取正式结论。

采集器将问题作为一条用户消息，按冻结思考设置套一次模板，最多 32 条一组，尾组不补题。LongBench-v2 和业务集复用[同步引擎适配](../scripts/switch_rewrite_vllm.py)逐步读取真实 ID，再独立解码为完整回答。GSM8K 由同一引擎在采样时启用原生字符串停止 `Question`，核对实际 ID、停止原因和停止前回答。三套数据均将生成的停止 token 计入输出数。这个过程不计入固定批性能指标。

`timeout_s` 是每个数据集每轮的正整数秒数，示例的 3600 秒仅用于展示传参。超时或异常会尝试取消未完成请求，适配器仍须处理阻塞调用、彻底释放并独立保留失败原件。每轮调用一次 `save_private_run(raw)`，由可信记录方将原件写入仓外私有位置并返回独立核对的 `digest(raw)`。原件含运行臂、轮次、服务绑定、输入和输出 ID、回答、停止设置与本地计时。采集器不把本地计时当作服务租约时钟，不接受缺失或不一致的归档摘要。不得对外打印原件。

## 自定义可信适配器

`activate(name, arm_spec, binding)` 返回上下文管理器，进入时提供 `(active, generate)`。按已有回放顺序分别启动 `new_native`、`new_optimized`、`old_best`，上一臂释放完成再启动下一臂。禁止复用性能服务、采样器或结果。适配器核对实际加载的模型、分词器、并行设置、模板、环境、开关和短样本验证结果，逐项提供真实记录。照抄调用方期望值无法证明生效。

- `binding` 含 `scope`、`contract_sha256`、`collector_sha256`、`arm_sha256`、`settings_sha256`、`devices`、`environment_sha256`、`template_sha256`、`generation`、`clock_sha256`。
- `active` 是完整生效字段加 `fresh=True`、`released=False`、`start_ns`、`lease_sha256`、`service_sha256`、`canary_sha256`、每个 Rank 独立的 `rank_proofs` 摘要数组。退出时把原对象的 `released` 置为真，再补 `end_ns`、`release_sha256`。时间使用与性能租约相同的单调时钟。异常时适配器仍负责停服和释放。
- 每臂调用 `generate(dataset, repetition, prompts, generation)` 共九次。每次传入同一个数据集按原序构造的完整题目元组、从 1 起的轮次和冻结参数，不传参考答案。按合同并发 32、关闭流式输出、保留自然停止和各集停止条件。每轮独立提交，禁止缓存旧回答、删题、重排或补跑。失败或超时应中止。
- 返回对象只有 `run_sha256` 和 `rows`。摘要指向这一次独立采集的私有原件。按顺序每行仅含 `ok`、`prompt_sha256`、`input_ids`、`response_text`、`output_tokens`、`finish_reason`。提示摘要按传入题目的 UTF-8 字节计算。输入 ID 来自应用冻结模板后实际送给模型的序列，排除填充。输出必须是完整回答和正整数 token 数，正常停止为 `stop`，截断为 `length` 且须达到上限。

采集时核对同一分词器上的实际 ID 和提示摘要，拒绝同长度错位、旧身份复用或采集中的配置变动。兼容既有回放件，原始输入 ID 由适配器按 `run_sha256` 在仓外留存，交付件含提示摘要、输入长度、回答全文、预测摘要和逐题评分。回放能核对长度和重算评分，不能仅凭摘要证明服务身份或恢复输入序列。原件、路径、标签、回答与合同均不得入库或公开。

## 自动判断和离线回归

三臂、三套数据、每套三轮，共 27 次独立运行。调用 [large.assess](../scripts/switch_large_quality.py) 复核原件，分别将候选与新原生、旧最优做配对比较。各分类和难度单独检查准确率、截断和基线波动。正式范围内，`within_limits` 表示两项对照均未超限，`regression` 触发否决，`inconclusive` 需要复核。不同分词器的旧模型对照不能判定通过。相对比较不能证明绝对质量达标，也不签发部署许可。

合成夹具始终为 `diagnostic_only`，CPU 诊断计划拒绝激活。专项在本地使用临时合成标签和夹具，不连接服务。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p switch_cycle_quality_cases.py -v
~~~
