# 首轮缺少老模型对照时的正式配对

首次从 A 切换到 B，若没有可回放的 A 同模型正式对照原件，可以先在 A 上独立比较原生配置和一个配置候选。胜者只对该组配置、模型版本、硬件和负载有效。平局、各档胜负不一致、任何主指标退化、输出不一致、缺 Rank 记录或未结清都不能选用。短样本价格校准不能决定胜负。

两套 27B 目录可直接走[自动准备与接续入口](SWITCH_ASCEND_CONTROL_BUNDLE.md)，重建独立输入与两臂合同，并在同一预算下复核短测支出和后续需求。以下为复核单项时使用的底层接口。

## 无卡准备

由维护者在私有工作区使用现有接入流程产生的 `case`（A → B）和 `old`（A），两者使用相同硬件与输出上限。旧端配置候选从 `capacity.old.candidates` 中选取，排除与原生引擎参数相同的候选。带 MTP 或视觉分支的 27B 还需取得[双端独立复核结果](SWITCH_ASCEND_AUX_REVIEW.md)，按接入时的 A、B 顺序传入 `catalog["auxiliary_layouts"]`，由程序调整内部角色。和 [Ascend 运行器](SWITCH_ASCEND_HOST.md) 一样，镜像清单、包摘要和物理资源摘要均需独立核实。以下示例只准备计划，目录顺序始终为 A、B。

```python
import switch_ascend_control as control
import switch_ascend_screen_source as screen
from switch_trial import digest

bindings = dict(case=case, old=old, image=image,
                archive_sha256=package_pin, hardware_sha256=hardware_pin)
layouts = catalog["auxiliary_layouts"]
plan = control.prepare(source, target, config=config, auxiliary_layouts=layouts, **bindings)
cohort = screen.build(source, paths, case=control.control_case(case, old))
```

两套目录都需通过权重身份、分词和上下文预检。计划内部沿用通用协议字段，`new_native` 和 `new_optimized` 都加载 A，`old_best` 位置仅绑定 B 的真实身份以便检查方向。这里没有 B 的价格、会话或成绩。27B 候选需经源模型自己的容量搜索和有效运行参数检查，目前支持配置变更，保持分块开关不变。此流程不加载本地补丁。

## 独立校准、审批和结算

1. 独立审查并固定 `digest(cohort)`。对 `control.NATIVE` 和 `control.TREATMENT` 分别用 `switch_ascend_calibration.prepare(source, cohort, name=name, old=case, image=image, archive_sha256=package_pin, hardware_sha256=hardware_pin, expected_cohort_sha256=cohort_pin, config=cfg)` 生成合同。原生的 `cfg=None`，候选为同一份 `config`。仅在满足资源调度、独占、时限及授权条件后分别通过已有 `switch_ascend_calibration.run` 执行。两次分配、租约与结算相互独立。
2. 审核方核对两份合同和完整校准原件。审查记录 `selection` 包含 `reviewer_sha256`、`plan_sha256=digest(plan)`、`cohort_sha256=cohort_pin` 和 `captures`。后者映射两个臂名到各自的 `contract_sha256`、`result_sha256`。交接独立固定的 `selection_sha256`。以原件映射 `results` 调用 `control.draft(plan, results=results, selection=selection, selection_sha256=selection_sha256, image=image, archive_sha256=package_pin)`。它只计价两段，包含预热、补齐和尾部。此步骤不会启动引擎。
3. 调度方核对新任务摘要和完整卡时预算，另行分配，设置硬截止。由受控 Linux 进程调用 `switch_ascend_control_run.run(source, target, folder, shared=shared, grant=grant, grant_sha256=grant_pin, approve=approve, archive=archive, archive_sha256=package_pin, release=release, case=case, old=old, config=config, auxiliary_layouts=layouts, results=results, selection=selection, selection_sha256=selection_sha256)`。授权对象的 `review_sha256` 绑定以上草案摘要。审批方还须逐次批准登记及两段支出。复用真实 Rank 探针、引擎会话、逐段释放及共享结算。异常保留原件与未结清状态，禁止沿用租约。
4. 固定 Batch 1、5、8、16 各覆盖原始 query_rewrite 的 357 行，每档每臂预热一轮、正式三轮。两段依次为 `front/batches`、`front/coverage`。完成后预算状态为 `control_complete`，无第三段。单独验证本阶段不提供在线并发、业务精度或跨代收益结论。

### 复核两份校准账目

两份校准原件都要保存在私有目录。每份保留当次调度的 `grant`、独占租约所有者 `owner` 及审批回调返回的 `approval_sha256`。校准程序用合同重算审批请求，再逐项核对租约、采集原件、释放、卡纳秒和首笔结算记录的摘要。摘要校验之外仍须由独立调度方确认授权。仅凭分配编号和金额不能复原这条记录。缺字段的旧版结果回到原提交复核，不能自行补填。

两个校准和正式配对使用相同的物理卡顺序、硬件摘要与主机启动时钟，各有独立分配。校准区间不能重叠。更换设备或重启后需重新确认可比条件并生成匹配的校准。对 `control.draft` 已复核的原件，可用 `switch_ascend_calibration.check_allocations(results.values())` 读取合计已用卡纳秒。调度方先将已用卡时计入本轮总账，再为后续正式两段另行批款，禁止重复扣款。

测试使用单 Rank 的字节模型夹具与独立 CPU 测试账本。早期实现允许更换分配编号或结算摘要后仍从四档数据计价。当前测试覆盖这两类反例、审批复用、缺少所有者、实际支出不符、租期重叠、物理卡变化和正式沿用旧分配。生产入口始终拒绝 `cpu_test`。

## 交给原换模流程

版本边界涉及预检的 `query_rewrite` 摘要及预算审批的 `rewrite_budget` 摘要。历史原件保留在对应提交独立回放。按新版运行时重新预检、计价、审批，禁止改写历史摘要。原件含私有资源映射及归属信息，工作目录和共享结算目录均须独立于仓库及模型目录。

在私有目录独立审核 `comparison.json` 和结算流水，固定文件原始字节的 SHA-256。通过 `switch_ascend_incumbent.select(path, expected_sha256=approved_file_hash, **bindings)` 复验计划、原始两段数据、逐次激活、释放和实际卡时。通过后仅将返回的 `old` 作为下一次 A → B 的对照配置，另交同一原件及审核摘要供原流程复核。下一轮需重新计价、审批，做新原生和新优化配对、换代对照与独立精度验收。不得使用冷启动记录替代换代验收或声明全局最优。

离线小测试不访问设备，不生成可接受的真机成绩。

```text
python -B -X utf8 -m unittest discover -s tests/switch_extras -p "switch_ascend_control*_cases.py" -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p "switch_ascend_incumbent_cases.py" -v
```
