# 首次换模的四档短时校准

默认使用单前端。若合同显式指定[多前端 DP](SWITCH_ASCEND_REPLICAS.md)，在对应臂的 `prepare` 和 `run` 传 `coordinated_dp=True`。原生对照保持关闭。多副本短测必须回放本地设备分区、逐 Rank 激活和四档槽位路由。旧端多副本胜出后由[换模接续器](SWITCH_ASCEND_HANDOFF.md)为 `old_best` 同时提供 `old_original` 和 `old_best_evidence_sha256`。仅在[目标端多副本](SWITCH_ASCEND_TARGET.md)另行启用并复核后，才可将匹配的短测用于三臂报价。

[校准入口](../scripts/switch_ascend_calibration.py)在首次换模缺少完整四档历史时，用独立的短时授权采集单臂报价。先冻结输入和配置，再逐臂采集、核对结算并生成[未批准的审核草案](SWITCH_ASCEND_REVIEW.md)。已有同条件完整历史时，优先检查[四段原件复算](SWITCH_ASCEND_QUOTE.md)的适用范围。

短测只服务于实验预算。每臂只有四组独立输入，不能计入 [357 条业务原件](../benchmarks/query_rewrite/README.md)的主测、补测、并发测试、精度或上线验收。禁止把筛选参考的整场费用拆成四档实测速率，也不要把一臂报价复制给另一臂。

每次校准的私有原件包含 `grant`、`owner` 和 `approval_sha256`。计价时复算授权、所有者、实际卡时、释放证明和结算摘要。多份结果应来自同一启动时钟、相同顺序的物理资源和不重叠的独立分配。原件含私有资源映射，禁止提交 Git。缺少这些字段的历史结果在原提交上复核。新合同应重新预检、计价和审批。

缺少旧基线时按[旧端首次配对](SWITCH_ASCEND_CONTROL_BUNDLE.md)自动筛选候选，分别准备旧端原生和旧端配置候选的合同，先结清这两次费用。随后用确认的旧端工况准备正式三臂。

## 离线冻结三臂

先按[独立原文](SWITCH_ASCEND_COHORT.md)或[固定训练集筛选](SWITCH_ASCEND_SCREEN_SOURCE.md)构建 `cohort`。四组按批宽 1、5、8、16 顺序排列，共 30 个互不重复的原文槽位。每组输出上限至少为 2。冻结完整 `cohort` 的独立摘要，保留原始工单 `case = cohort["case"]`。若还需要原生筛选参考，按[参考采集流程](SWITCH_ASCEND_REFERENCES.md)另行授权、采集及结算。

| 臂名 | 本地模型目录 | 配置和补丁 |
|---|---|---|
| `new_native` | 目标模型 | 使用目标工单的 baseline，禁用计算补丁 |
| `new_optimized` | 目标模型 | 显式提供不同的完整生效配置。纯配置候选保持补丁关闭 |
| `old_best` | 来源模型 | 可先[从历史原件恢复配置](SWITCH_ASCEND_INCUMBENT.md)，使用已独立审核的旧模型工单 baseline，禁用计算补丁 |

三臂使用同一份原文、硬件条件、总卡数、版本化镜像和观察包。分词时禁止隐式加特殊 token、填充、截断和有损回解。新模型两臂共用目标输入 ID 和停止规则。旧模型对相同文本重新分词，长度和 ID 可以不同。每条输入长度加输出上限及 MTP 宽度不得超出本臂上下文。每个副本的槽位数、序列数和单步 token 预算须足够，关闭前缀缓存。

以下片段在受信宿主程序中使用，将本提交的 `scripts` 置于 Python 模块搜索路径。模型路径、完整工单、已核实的镜像清单、[观察包](SWITCH_ASCEND_DELIVERY.md)、硬件和原文摘要均由独立材料提供。准备步骤读取本地模型及分词器，未启动引擎。用单个纯配置候选示范。

~~~python
import switch_ascend_calibration as calibration
from switch_trial import digest

case = cohort["case"]
patch_factory = patch_pin = None
arms = [
    ("new_native", new_root, None),
    ("new_optimized", new_root, candidate_config),
    ("old_best", old_root, None),
]

def arm_args(name, config):
    return dict(
        name=name, old=old_profile, expected_cohort_sha256=cohort_pin,
        archive_sha256=archive_pin, config=config, timeout_s=120,
        patch_sha256=patch_pin if name == "new_optimized" else None,
    )

contracts = [
    calibration.prepare(
        root, cohort, image=image, hardware_sha256=hardware_pin,
        **arm_args(name, config),
    )
    for name, root, config in arms
]
contract_pins = [digest(contract) for contract in contracts]
if any(c["capacity"]["feasible"] is not True for c in contracts):
    raise ValueError("insufficient calibration capacity")
~~~

容量估算以每组实际最长输入和完整输出上限为准。检查各臂的 `capacity`，真实采集只接受 `feasible=True`。`timeout_s` 取 1 至 600 的整数秒，用于单次调用与分组检查。每臂将合同交给外部审核方，独立留存合同摘要。任一模型、配置、权重、分词器、镜像、观察包、补丁、输入或协议版本改变时重建并重新审核。

## 授权后的单臂采集

本页不授予真机或设备权限。仅在当前授权范围内、被监控任务已交接、现场 MAIN 确认独占且重新核实物理映射、进程、共享锁、预算和硬截止后，才可在已审核的 Linux 环境调用 `run`。没有独占确证时只保留冻结合同。遵守[值守与资源交接约束](SWITCH_CAMPAIGN.md)和[运行器说明](SWITCH_ASCEND_HOST.md)。禁止复用历史授权、干预其他进程或修改官方镜像和框架。

每次调用仅采一臂。按上表逐次执行，示例中 `approved_index` 分别取 0、1、2。先核实上一臂结算和资源释放，再向调度方取得下一臂的新授权。每个候选都要单独冻结与执行。不得用本地摘要函数替代审批回调。以下函数一次只消费一份已签发的授权，输入不能来自不受信的可执行代码。

~~~python
def collect_one(i, *, grant, grant_pin, approve, private_new_folder):
    name, root, config = arms[i]
    if grant["review_sha256"] != contract_pins[i]:
        raise ValueError("different approved calibration")
    return calibration.run(
        root, cohort, private_new_folder,
        shared=shared, grant=grant, grant_sha256=grant_pin, approve=approve,
        archive=archive, release=release,
        patch=patch_factory if name == "new_optimized" else None,
        **arm_args(name, config),
    )

if __name__ == "__main__":
    result, result_pin = collect_one(
        approved_index, grant=grant, grant_pin=grant_pin,
        approve=authorize_operation, private_new_folder=private_new_folder,
    )
~~~

- `grant` 使用 `switch-ascend-grant/v1`，范围为 `ascend`。分配 ID、硬件摘要、物理卡序列、卡纳秒限额和到期时间由调度方提供。每个 `review_sha256` 绑定所执行臂的完整合同。调度方逐次核对 `action="quote_calibration"`、合同及授权摘要，并在外部强制执行总时限和资源独占。
- `shared` 是统一的私有持久结算目录。`private_new_folder` 必须是模型和仓库以外的全新私有目录，每次调用独立使用。`release` 是已登记的镜像版本键。宿主复查实际镜像、压缩包与工作进程源码、物理和逻辑卡映射。
- [采集器](../scripts/switch_ascend_calibration_capture.py)在一次激活中顺序提交四组，使用温度 0、种子 0 和正常停止规则。每个请求须返回至少两个 token，结束原因为有效停止或恰好达到预先冻结的输出上限。逐组保留时钟、实际 token、Rank 步及槽位。失败、超时、输入漂移、工作进程缺失或不完整输出不能用于报价。
- 正常完成时 `00000000.json` 保存原始采集，`00000001.json` 保存包含合同、原件、证明、租约与结算的结果。另有逐 Rank 审计记录。文件封装附带 `sha256`，读回时先取出该字段，再用 `digest` 校验正文及独立留存的摘要。原件和输入只保存在私有目录。

## 逐 Rank 激活和回退

计算补丁默认关闭。仅优化臂可同时传入可信的 `patch` 工厂和审核过的 `patch_sha256`。切换为插件候选时，先设置示例中的 `patch_factory` 和 `patch_pin`，再重建合同。当前接口还要求候选生效配置不同于目标原生配置，不能靠仅替换补丁摘要满足这一条件。

[Rank 运行时](../scripts/switch_rank_runtime.py)核对启动前状态、激活摘要、进程身份和工作分片。未启用补丁时状态应保持不变。启用时每个 Rank 都须报告同一个已审核补丁且状态发生变化。退出时逆序撤销修改，复核每个 Rank 的状态恢复、补丁清空、静默和释放，再核对宿主关闭。短测成功仍须在正式交付中独立验证禁用、卸载重启、性能、精度及资源释放。

异常路径尝试释放本任务创建的运行时。在采样或结算失败时保留失败记录，未确认释放的租约进入隔离，原始起点和独占标记供调度方核账。中断后先查看原分配及账本，不得自行清除标记、覆盖原件、自动重跑或漏记失败费用。每个成功结果需要一次结清、无待结和无超支，实际卡纳秒等于租约起止时差乘以卡数。三个臂的分配和租约均须互异。

## 复算费率与审核草案

取得独立留存的单臂合同摘要及结果摘要后，先运行 `calibration.rates(result, expected_sha256=result_pin, expected_contract_sha256=contract_pin)`。它核验原始记录和释放证明，仅接受已经结清的 Ascend 结果。每档独立调用[单档计价](SWITCH_ASCEND_QUOTE.md)的 `estimate_batch`，各档都预留一次完整启动及释放。后一档还会计入与前一档之间的停顿。分阶段速率向下取整，缺少独立解码或必需的草稿活动时拒绝报价。

以下示例为独立审核方提供的选择记录结构和重建调用。三份结果及两类摘要按同一顺序排列。独立留存的 `selection_pin` 来自审核方。不可在收到材料后自行将待验对象的摘要充作授权。

~~~python
results = [native_result, optimized_result, incumbent_result]
selection = dict(
    schema="switch-ascend-calibration-selection/v1",
    reviewer_sha256=reviewer_pin,
    old_best_evidence_sha256=approved_old_file_sha256,
    captures=[
        dict(contract_sha256=native_contract_pin, result_sha256=native_result_pin),
        dict(contract_sha256=optimized_contract_pin, result_sha256=optimized_result_pin),
        dict(contract_sha256=incumbent_contract_pin, result_sha256=incumbent_result_pin),
    ],
    remaining_card_ns=available_card_ns,
    reprofile_s=reserved_reprofile_seconds,
    cohort_sha256=cohort_pin,
)
proposal = calibration.draft(
    results, selection=selection, selection_sha256=selection_pin,
    case=case, old=old_profile, catalog=catalog, old_original=old_evidence_path,
    image=image, archive_sha256=archive_pin, hardware_sha256=hardware_pin,
    patch_sha256=patch_pin,
)
~~~

`old_best_evidence_sha256` 是[旧基线同模型对照文件](SWITCH_ASCEND_INCUMBENT.md)字节的 SHA-256。程序会重放原件并核对所选配置，审核方仍须判断历史覆盖面和适用条件。短测本身不能证明最优。必须有且仅有两个控制臂和 1 至 129 个候选。同一份草案内所有候选共用相同补丁绑定。各臂结果按 `captures` 逐项核对，禁止替换配置或复用分配。

`remaining_card_ns` 是调度方核实过的实际剩余卡纳秒，须扣除已用及已占用额度。`reprofile_s` 是独立预留的正整数复采秒数。新工单的短筛报价取新原生和候选各档的最低阶段速率，启动与释放最大和加上各臂四档组开销之和的最大值，向上取整到秒作为 `setup_s`。旧最优的四档费率另列。保守计时可能重复覆盖混合窗口和启动开销，短输入也可能低估长上下文、额外编译和不同并发带来的成本。若缺时限或余量，保留待审，不自动放行。

后续将 `proposal["case"]` 和 `proposal["review"]` 配套交给[派发前检查](SWITCH_LARGE_DISPATCH.md)。新报价会改变工单摘要，需重新核对相应绑定并另行取得审批和授权。短测结果不提供 `performance_measured` 或 `quality_evidence` 通过结论。

## 离线复验

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_calibration*_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_quote_cases.py' -v
~~~

本地夹具用于检查拒绝路径、计价、回退和结算约束。实际设备采集、插件卸载重启与质量测试仍需另行验收。
