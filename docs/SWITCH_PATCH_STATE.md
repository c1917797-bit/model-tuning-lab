# 计算补丁计时前的逐层对照

只在已确认关键路径收益或存在算子缺口、需要本地计算补丁时使用。纯配置和框架复用保持原路径。入口默认关闭。此检查不能代替接入所需的原生和上游对照、四套公开精度集、业务验收或正式性能测试。

## 先冻结候选，再独立计费

1. 在[旧端对照交接](SWITCH_ASCEND_HANDOFF.md)中给 `prepare` 传已审核的 `patch_sha256`。旧最优和新原生保持关闭。候选必须使用登记的 0.30.0 镜像、BF16、单组 TP 多 Rank、DP1、PP1、eager 和冷缓存，禁用 MTP。短输入必须能一次完成 Prefill。覆盖原有实例 `compute_logits` 的补丁无法与当前观察器共用，须另行评审。
2. 先结清排在前面的校准。收到 `needs_patch_state=True` 时，用 `handoff.patch_request` 取得这一个候选的参数和余额。在[探针模块](../scripts/switch_ascend_patch_state.py)用该组参数重验实际分片、词表、模板、停止词元、框架、观察包、物理映射和配置。默认取原始业务集首条输入的前 32 个词元，解码 3 步，重复 3 次。若接入时已冻结其他输入，必须按原摘要供给相同词元。不得缩短正式数据集。
3. 调度方在独占资源和硬截止时间内为该合同独立分配额度，逐次审查操作。每次启动全新进程组，依次禁用、启用、卸载后重启。只在第二组通过原有 `quality_patch` 开启计算补丁。每一组记录独立许可、逐 Rank 生效配置、请求、缓存、隐藏状态、logits、生成词元、恢复及退出证据。复用进程、工作进程不齐、换配置、错误的分片映射或未确认退出均不能通过。未确认释放时保留隔离标记，交由调度方核账。
4. 每次释放后即对照第一次禁用结果。出现首差时保留轮次、组别、步骤、层和字段，停止后续派发。已结清费用仍计入总额。失败后由调度方从下一次可用额度中扣除这次实际消耗，不能沿用旧许可。成功后在校准及重放时合并已花卡时，避免重复计入。不要把本轮探针的用时混进正式 TTFT 或 TPOT。
5. [校准](../scripts/switch_ascend_calibration.py)和[正式计时](../scripts/switch_cycle_engine.py)前使用[独立重放](../scripts/switch_patch_evidence.py)重新读私有原件和租约，检查同硬件、同卡序、同时钟域、分配互异、先后顺序、费用及关闭摘要。每个候选都要有自己的对照。快筛仍使用未打补丁的配置，不能把快筛收益归因于补丁。进入正式计时前再次核验实际胜出配置。

## 调度方调用顺序

下例只说明接口衔接。所有参数均来自已审核的当前工单和独立调度器，不产生授权。原件和进程信息只留在仓库外的私有目录。直接调用 `calibration.run` 时同样需要 `patch_state`。

```python
import switch_ascend_handoff as handoff
import switch_ascend_patch_state as probe

# prefix contains packet, expected_sha256, results and result_pins
args, remaining_ns = handoff.patch_request(**prefix)
contract = probe.prepare(target, **args, image=packet["image"],
    hardware_sha256=packet["hardware_sha256"], resources=packet["resources"],
    physical=physical, visible=visible, prompt_ids=frozen_ids)
# Independently approve the digest of contract and reserve calibration credit.
pair = handoff.run_probe(target, **prefix, **probe_authorization,
    shared=shared, archive=archive, patch=factory, prompt_ids=frozen_ids)
result, result_pin = handoff.run_next(source, target, private_folder,
    **prefix, **calibration_authorization, old_original=old_original,
    shared=shared, archive=archive, patch=factory, patch_state=pair)
```

两份授权各自包含 `grant`、独立摘要 `grant_sha256` 和核准回调 `approve`。按轮次把结果及独立摘要接回前缀。最后的 `handoff.draft` 会生成待审的 `delivery_draft`。由审核方核对每个运行时对应的配置及原件摘要，再向[正式宿主](SWITCH_ASCEND_HOST.md)传入下列字段。

```python
patch_states = {
    row["contract"]["arm"]["runtime_sha256"]: row["patch_state"]
    for row in results if row["contract"]["name"] == "new_optimized"
}
delivery_binding = (draft["delivery_draft"], approved_delivery_sha256)
```

新生成的绑定为 `switch-cycle-patch/v2`。旧单候选 v1 同样要有独立逐层原件。一次审核不得同时给未验证配置放行。授权、独占、进程退出、时限和资源回收需要现场确认。服务并发、四档固定批和独立精度仍分别验收。

## 本地复现与回退

在仓库根目录执行以下命令。使用临时微型权重、CPU 内存事件和测试账本。未调用 Ascend 引擎，生产路径拒绝测试凭证。

```powershell
$env:PYTHONPATH = 'scripts;tests/switch_extras'
python -B -X utf8 -m unittest switch_ascend_patch_state_cases switch_patch_activation_cases switch_patch_parity_cases switch_ascend_trace_driver_cases switch_ascend_handoff_cases
```

回退时先停止派发，确认各 Rank 已卸载并清退本任务的进程和锁。重启后按无补丁配置准备新的定价和工单。历史原件保留在原版本下只读回放，不要用旧包摘要授权新脚本。
