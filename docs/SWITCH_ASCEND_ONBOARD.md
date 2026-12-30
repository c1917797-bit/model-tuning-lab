# 两个 27B 目录生成待审工单

[接入入口](../scripts/switch_ascend_onboard.py)接收两个本地模型目录、独立版本清单、硬件约束、基线与搜索范围。当前实现覆盖 Qwen3.6-27B 到 Qwen3.8-27B 的 BF16、带索引、纯文本路径。其他架构先走[通用双模型入口](SWITCH_LARGE_PAIR.md)。本阶段只读取文件、计算摘要、分词和离线筛选。不会加载模型、启动推理框架、申请设备或部署。

## 复现步骤

用完整提交号固定查询版本，分别记录模型名、版本、请求来源和[独立清单](SWITCH_CHECKPOINT_ORIGIN.md)原始字节的 SHA-256。文件行的 Revision 表示该文件最近修改的提交。不能把第一片权重的 Revision 当整套发布版本。响应标识可能变化，不要重新序列化清单。审核方应独立核实版本标签与清单来源。

在私有目录准备 `policy.json`。下例使用仓库模板复现容量反例，设备、内存和框架字段仅为规划假设。实际审核前应提供当前工况，明确允许探索的预算值。

~~~python
import json
from pathlib import Path

base = json.loads(Path("configs/switch_joint.json").read_bytes())
policy = {k: base[k] for k in (
    "hardware", "limits", "baseline", "space", "max_trials", "max_candidates"
)}
policy.update(
    framework=base["model"]["framework"], chunked_prefill=True,
    workloads=[dict(batch=n, input_tokens=128, output_tokens=16, weight=1)
               for n in (1, 5, 8, 16)],
    models=dict(
        source=dict(name="Qwen3.6-27B", revision=old_revision, listing_sha256=old_pin),
        target=dict(name="Qwen3.8-27B", revision=new_revision, listing_sha256=new_pin),
    ),
)
with Path(private_directory, "policy.json").open("x", encoding="utf-8") as out:
    json.dump(policy, out, sort_keys=True, allow_nan=False)
~~~

`screen-paths.json` 填写[独立筛选集](SWITCH_ASCEND_SCREEN_SOURCE.md)的五个本地路径，键为 `gsm8k_train`、`gsm8k`、`mmlu`、`longbenchv2` 和 `humaneval`。缺少原件时可以省略整个 `--screen-paths`，报告会列出待办，不能进入校准。输出必须是仓外、权重目录外私有目录中的新文件。

~~~sh
python -B -X utf8 scripts/switch_ascend_onboard.py OLD NEW \
  --source-listing PRIVATE/old.raw.json --target-listing PRIVATE/new.raw.json \
  --policy PRIVATE/policy.json --screen-paths PRIVATE/screen-paths.json \
  --out PRIVATE/unpriced.json
~~~

Python 调用 `prepare(source, target, policy=policy, listings=listings, paths=paths)` 使用相同流程。两份清单值为 bytes，路径映射值为 Path。默认使用[这对配置的已审选项](../configs/switch_qwen36_qwen38.json)，其他同布局版本需传入与两端配置摘要匹配的独立选项表。拒绝把旧的检查点审批、价格或引用带入新工单。

## 可选的 27B 异步筛选

在保存上述策略前，可以给新模型加一份到达轨迹。下面用合成时刻演示同时到达和延迟到达，时间单位为毫秒。运行示例时将仓库的 `scripts` 目录加入 Python 模块搜索路径。先用[独立筛选集](SWITCH_ASCEND_SCREEN_SOURCE.md)确定两端能完整编码的长度，再绑定轨迹。更改长度、输出上限或权重后重算每组摘要。

~~~python
from switch_trial import digest

policy["traffic"] = [
    dict(
        workload_sha256=digest(w),
        concurrency=w["batch"],
        cache_hit_rate=0,
        arrivals_ms=[(i + 2) * (j // 2) for j in range(w["batch"])],
    )
    for i, w in enumerate(policy["workloads"])
]
policy["batch_timeout_ms"] = 2.5
~~~

- 四组分别提供 1、5、8、16 个不同的筛选输入。每组 `concurrency` 表示该组提交的请求数。每臂在同一时钟上调度全部 30 条请求，客户端在途上限由候选配置的 `concurrency` 决定。可选的 `batch_timeout_ms` 用于估计批等待特征。实测按单调钟和实际下发时刻计算，不人为给每条请求增加等待。
- 每组到达时间非负且不递减。每个槽与原请求、输入长度和输出上限绑定。当前 27B 校准只支持冷缓存。独立诊断批仍按[复采流程](SWITCH_PROFILE_BATCH.md)选取。同一轨迹下的筛选结果不能代替四档正式并发结果，也不能填充固定批验收表。
- 末条请求必须在单臂超时之前可下发。整轮上限为 600 秒，实用超时还需留出生成和收尾时间。筛选预留按两臂各自卡数、一次启动、全部输入输出及最晚到达时间计算，另计暖机、重复和复采。固定批和旧端校准仍按各自的四组计算。
- 按[交接流程](SWITCH_ASCEND_HANDOFF.md)复核目标时序。修改时间、命中目标、权重、等待参数或删除轨迹会使原工单失效。保留已付账本，重建受影响的合同与报价，重新审核。回退时同步恢复控制器和配套工单，禁止复用过期授权。

用以下命令离线复核接入、交接、计费与两轮选点回放。测试使用 CPU 进程、模拟引擎和受控价格。第一轮改变候选，重启后第二轮使用复采结果，复读已经结清的历史不再发起采集。没有真机分数。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_arrival_*_cases.py'
~~~

## 如何使用输出

`source_control` 和 `target_control` 分别给出两端的首个待测配置、分组调度下界和暂不可启动的配置。`capacity` 保留多 DP 方案供后续联合寻优。后续运行需核对工单中的 vLLM、vLLM Ascend 和 CANN 版本及所需的 18 个接口签名。见[从两套模型接续旧端基线](SWITCH_ASCEND_CONTROL_BUNDLE.md)。

| 动作 | 下一步 |
|---|---|
| `review_origin` | 按 `origins` 定位清单、元数据或分片组差异，保留原始权重和失败证据 |
| `revise_baseline` | 查看两端的 `capacity`，检查 HBM、KV Cache、并行、上下文与补测分组约束 |
| `revise_screening` | 单独检查短样本的长度、并发和每步令牌预算 |
| `revise_search_space` | 没有不同的有效引擎设置，检查可调范围 |
| `review_inputs` | 独立复核 `pending`，以 `case`、`old`、`catalog`、`treatments` 和可选 `cohort` 继续 |

只有最后一种动作的命令行退出码为 0。前四种为 3。输入损坏或校验失败时命令报错。每个目录只扫描一遍权重内容，同次处理复用内存中的分片、张量和分词结果。结束时复核文件身份和元数据。正式派发仍重新读权重，外部缓存不能替代派发前检查。

1. 先核对 `baseline_revision`。检查 `limits.fixed`、`limits.screening` 和 `limits.scheduler`。三项分别覆盖双端固定批主测与补测、四档独立筛选组、原生调度器的最低要求。仅在原值不足时，从已给定的范围内取满足三项的最小值，再复算两端的显存、上下文与调度条件。若提供原文，还要按实际分词结果逐端检查。建议值需要复核，不能由此推断显存充足。
2. `treatments` 只保留真实引擎参数不同且同时满足筛选负载和固定分组要求的配置。只改变并发标签或批次标签的组合不重复计价。正式在线并发 1、5、8、16 仍需另外实测。
   另查 `target_replica_preview`。只有外置 DP 可行时，`treatments` 为空，`pending` 列出 `target_replica_review`，工单仍可进入 `review_inputs`。预览保留候选、容量拒绝统计和排除理由，原工单不写入多副本开关。按[目标副本审核](SWITCH_ASCEND_TARGET.md)显式启用后再独立复算。若旧端也只有多副本可行，按[旧端对照](SWITCH_ASCEND_CONTROL_BUNDLE.md)单独审核。
3. 初始目录审批标志为 false。可选 `--rootfs` 在指定的隔离 CPU 环境下同时导出[两端 MTP 和视觉实现参考](SWITCH_ASCEND_AUX_REVIEW.md)。复核发布来源、四项参考、镜像和硬件身份。按[历史对照](SWITCH_ASCEND_INCUMBENT.md)确定旧端控制。没有合格的同模型原件时准备[独立配对](SWITCH_ASCEND_CONTROL.md)，实际测量前保留待验。
4. 保留未计价工单摘要。按[原生参考](SWITCH_ASCEND_REFERENCES.md)、[逐层验证](SWITCH_ASCEND_STATE.md)、[短测计价](SWITCH_ASCEND_CALIBRATION.md)和[派发审核](SWITCH_ASCEND_REVIEW.md)继续。修改配置、参考或价格后，重新生成受影响的绑定。所有采集均需独立授权与现场调度。

## 真实输入的离线反例

- 固定版本为 Qwen3.6-27B 的 `c53c4820996523bb6413f1002e24c5dfb0bad548` 和 Qwen3.8-27B 的 `6e218df9c23850fe143662112737b1fcb62ee880`。两份权重分别为 15 片和 18 片，每端均有 1,199 个张量、27,781,427,952 个参数。全部分片的文件名与内容摘要聚合均匹配各自清单。旧端另一份快照的 `chat_template.jinja` 与 `tokenizer_config.json` 同时失配。只看权重会漏掉该差异。
- 旧环境无法导入 SciPy 优化模块。现在[最小代价覆盖](../scripts/switch_planner.py)在导入失败时用有限枚举求解同一个整数目标，保留精确十进制代价、互斥、组合费用与干预范围。超过规模或搜索上限就报错，不交付局部解。该对模型选择 `reuse-kv`、`reuse-unchanged` 和 `verify-runtime`。1.6 小时来自选项表的规划价格，未实测接入工时，未触发算子生成。
- 对原始 357 行分端编码，两端最长均为 3,986 个输入令牌。采用 TP4、DP1、PP1、每请求分块 1,024，四档的保守单步预算分别为 1,024、5,120、8,192 和 16,384。模板 8,064 无法覆盖后两档。当时先截取候选再检查固定批。提议 16,384 后每端离线检查 768 个组合，19 个通过容量筛选，排除等效设置后得到 18 个候选。其中 7 个依赖多个 DP 前端，当前[同步入口](SWITCH_ASCEND_CONTROL_BUNDLE.md)保留 11 个供进一步审核。30 条筛选输入均为 128 个目标令牌，逐层探针冻结 32 个输入令牌。无 NPU 推理、性能、精度或节省卡时结论。

~~~sh
python -B -m unittest discover -s tests/switch_extras -p 'switch_ascend_onboard_cases.py'
python -B -m unittest discover -s tests/switch_extras -p 'switch_large_search_cases.py'
python -B -m unittest discover -s tests/switch_extras -p 'switch_ascend_target_cases.py'
python -B -m unittest discover -s tests/switch_extras -p 'switch_profile_batch_cases.py'
python -B -m unittest discover -s tests/switch_extras -p 'switch_checkpoint_origin_cases.py'
python -B -m unittest discover -s tests/switch_extras -p 'switch_ascend_incumbent_cases.py'
~~~
