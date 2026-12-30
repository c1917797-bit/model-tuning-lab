# 从旧模型对照接续三臂换模

[旧端对照](SWITCH_ASCEND_CONTROL_BUNDLE.md)仅在原生与候选有一致的吞吐赢家、其他指标无取舍、主测和补测输出有效且两段均已结清时，才可提供旧端参考。只在已比较的两种配置中选优。旧模型的短测价格、请求编码、审批和租约均不能直接带入换模。

[接续代码](../scripts/switch_ascend_handoff.py)把第一次校准、旧端正式对照、第二次校准和换模预算串联。以下代码由受控调度进程运行，`scripts` 在模块搜索路径内。所有原件和目录均在仓库外。离线准备没有分配权限。

自动生成的并发工单默认使用 `supervisor="builtin"`。若旧端赢家或任意候选有多个 DP 副本，须在准备时指定经过评审的 `supervisor="external"`。定价后不得切换。传入非空 `patch_sha256` 时，按[逐层对照流程](SWITCH_PATCH_STATE.md)单独给每个候选核账，再开始其短测。不要把探针和短测授权合用。

## 新模型带到达轨迹时的交接

旧端对照只校准旧模型。反向构造的占位参数使用 `bundle["plan"]["preflight"]["profiles"]["old"]`，不得用带时序的接入工单直接替换。转入换模后，目标工单、筛选集和各次校准均须保留当前完整的目标摘要。逐项检查每份合同的模型身份、角色、目标与旧端摘要、筛选集摘要及次序。修改到达时刻后，仅重算外层摘要不能放行历史合同。仍然独立有效的旧模型对照可以重新核验。

## 选出旧模型的对照配置

`control_state` 沿用原先交给 `switch_ascend_control_resume.assess` 的整套参数，包含 bundle、独立摘要、两份短测结果及摘要、selection 及摘要和总卡纳秒。总额先扣除本链路以外的费用和失败消耗。使用同一次旧端任务输出的 `comparison.json`，上级调度器独立固定其文件字节摘要。校验两次短测与两段正式对照的硬件、设备顺序、时钟、分配、时间顺序和真实花费。取剩余额度，禁止按原报价抵扣或重复使用已消费卡时。

~~~python
import switch_ascend_handoff as handoff
import switch_ascend_handoff_resume as journal

packet = handoff.prepare(
    source, target, draft=onboard_draft, paths=screen_paths,
    control_state=control_state, old_original=comparison_path,
    old_best_evidence_sha256=approved_comparison_file_sha256,
    max_candidates=1, timeout_s=120,
    concurrent=dict(
        rootfs=extracted_image,
        session_s=approved_session_seconds,
        timeout_s=approved_request_seconds,
        cleanup_s=approved_cleanup_seconds,
    ),
)
~~~

上例开启完整换模的[独立并发准备](SWITCH_CONCURRENT.md)。这里的 `concurrent` 只描述未定价的工单。它由只读镜像和时间上限组成，不含执行授权。宿主执行时另传受信调度函数。只做固定批的独立任务可省略该参数。

旧端胜出后，系统按两端实际模型路径、上下文和生成配置提取模型卡摘要和停止符。使用运行时将看到的同一绝对路径。变更挂载位置、任一生成配置或部署框架时要重建计划。先核对三臂短测的停止条件，再把候选与服务预算一起送审。校准依赖独立许可，不能把本例当作可用卡的证据。

`stop_budget` 时保留已付记录，禁止申请下一组。`review_calibrations` 时重新编码目标筛选集和旧端输入，重新核对 357 条原文的容量与候选顺序。短测采用独立输入。默认按旧工单的目标端候选排序保留第一个可启动配置。可在准备时显式调整 `max_candidates`，总数仍受工单上限约束。接续器先核实原生样本与候选引擎身份，按顺序检查每个新配置能否与已保留配置共用同一诊断批。确实无解的配置会记录在 `profile_deferred`，理由为 `no_common_profile_batch`，后续配置可以递补。身份不符、搜索耗尽或全部无解时停止生成合同。首次报价按新原生、新候选、旧优选顺序。候选入选不代表快于基线。

旧端外置 DP 胜出时，仅 `packet["old"]["coordinated_dp"]` 为真。旧端短测在启动时重新校验同一份原件。旧端原生胜出则维持单前端。两种情况下，新原生和目标候选都不继承旧模型开关。跨代合同使用当前镜像、观察包、运行器和各自生效配置。更换这些输入后重新生成工单。

## 自动接续短测

在申请第一笔目标端校准之前检查 `packet["profile_plan"]`。确认[自动选批](SWITCH_PROFILE_BATCH.md)覆盖的长度、各副本 token 需求、缺失组和目标权重偏差。校准转报价时从实际合同重新生成诊断计划，审批摘要覆盖该计划及逐请求有序摘要。更换候选、分词器、样本或分块设置后重新生成工单。

为本次接续单独准备一个空的私有目录。目录下每份合同使用其摘要作为子目录名。[接续器](../scripts/switch_ascend_handoff_resume.py)读取每份原始采集及结算结果，对应 `00000000.json` 和 `00000001.json`。校验原件内容、独立批准记录、逐 Rank 激活和退出、时间顺序以及剩余额度。调度器将每次返回的 `result_pins` 持久化后传入下次调用。发生断号、上次摘要丢失、失败标记、未完成发布或资源未结清时，先核实原进程与调度账本，不重放已付任务。

~~~python
args = dict(packet=packet, expected_sha256=approved_packet_sha256,
            old_original=comparison_path, previous=last_result_pins)
status = journal.resume(source, target, private_calibrations, **args)
~~~

| 返回动作 | 受控执行 |
|---|---|
| `review_next_calibration` | 只读输出下一份合同摘要。调度器在核对独占、硬截止及成本后才可在同一调用中另传 `authorization`。该字典含 `grant`、`grant_sha256`、`shared`、`approve`、`archive`。每次最多执行一份。不能重用旧分配。 |
| `stop_budget` | 保留已结算费用与超支，不执行新任务。 |
| `review_captures` | 独立检查 `subject`，上级复核方加入 `reviewer_sha256` 与 `reprofile_s`。可以进一步降低剩余额度。固定整个 selection 摘要。 |
| `review_dispatch` | 对同一入口单独传 `dispatch`，含 `selection`、`selection_sha256` 和经过独立复核的 `catalog`，得到未批准的换模草案。不能同时传入运行授权。 |

## 三臂执行与复核

按[运行器说明](SWITCH_ASCEND_HOST.md)交给独立调度器。仅在旧模型外置 DP 获胜时为 `host.run` 补充 `coordinated_dp=True, old_original=comparison_path`。手工路径的 [review](../scripts/switch_ascend_review.py) 同样需要 `--old-original`。正式四段仍是新优化对新原生的主测、补测，再对旧优选的主测、补测。先验证第一组，失败时保留退化证据。旧优选只能在后两段或独立精度租约上启用外置 DP。

- [固定批证据](../scripts/switch_large_evidence.py)将后两段激活、物理分配与租约、逐副本原始身份和全局 Rank、退出与结算关联起来。历史再报价时复核同一份旧端胜出依据。缺失任一副本记录则拒绝复用。
- [独立质量会话](../scripts/switch_ascend_replica_quality.py)对各副本分别短探测，记录逐进程身份、实际参数、请求与回退。质量采集器最多并发 32，跨批轮转。固定批仍逐档为 1、5、8、16。质量并发无法替代在线性能四档。
- 启用[新模型多副本](SWITCH_ASCEND_TARGET.md)时，在上方的 `handoff.prepare` 和正式 `host.run` 均显式传 `target_replicas=True`。目标候选若使用多副本，从第一段起保存设备和退出证明。尚需独立验收新模型多副本 Profiling、在线服务、四套公开精度、逐进程卸载重启与真实卡时。业务敏感集缺参考答案时单列待验。

## 回归与回退

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_handoff*cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_incumbent*cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_fixed_replica_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_replica_quality_cases.py'
~~~

离线反例曾复现旧端多副本身份丢失、历史记录缺少激活证明仍通过、质量第 17 个请求被固定批限制拒绝。修复后，CPU 缩小调度完成四段与第 3 段到第 4 段的接续，回放不重新派发。两个前端和四个工作进程分别以 TP2 × DP2 和 PP2 × DP2 执行 32、1、1 个质量请求，两个副本各收到 17 条。模型输出、授权方和硬件均由测试夹具提供，不能用于报告设备收益或质量分数。

在 Linux Python 3.12.16 独立目录复核 154 份脚本和测试文件后，固定批与质量会话两组共 9 项测试通过。执行时禁用设备后端，未加载推理框架。此检查覆盖进程和控制流，真实通信、算子、显存峰值和服务指标仍待实测。

回退时停止本任务派发并结清租约，禁用和卸载观察包，确认服务、进程及资源均恢复。关闭外置 DP 需要重新选择经核实的单前端旧配置并重新报价。不得直接删去获胜配置的开关沿用旧回执。代码可用 `git revert` 撤销该阶段提交。历史原件保留在私有目录，使用对应版本回放。
