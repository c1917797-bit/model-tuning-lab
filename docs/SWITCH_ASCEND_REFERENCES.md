# 目标模型原生筛选参考

[采集入口](../scripts/switch_ascend_references.py)解决首次切换时缺少目标模型参考输出的问题。仅在需要时对原生模型单独审核、授权、计费和结清。该阶段不依赖后续搜索工单。参考只用于筛选同一个目标模型的改动，不能证明业务答案正确、公开集达标或性能提升。

## 冻结和复核

用[独立筛选负载](SWITCH_ASCEND_COHORT.md)准备未冻结工单。排除正式 357 条原文，禁止重复 ID、重复文本、截断或填充。原生基线关闭 MTP 和前缀缓存，把 `chunked_prefill` 放在工单顶层。调用方在受信代码中准备以下对象。

```python
import switch_ascend_cohort as cohorts
import switch_ascend_references as refs
from switch_trial import digest

cohort = cohorts.build(target, independent_rows, case=case)
contract = refs.prepare(
    target, cohort, image=image, archive_sha256=package_pin,
    hardware_sha256=hardware_pin, timeout_s=300,
)
review_pin = digest(contract)
```

这一步只检查模型身份、镜像、观察包、分词结果、输入形状和配置。授权方需复核实际硬件、预算与期限。授权必须独立签发，令新分配的 `review_sha256` 等于 `review_pin`。不得沿用性能工单或其他任务的租约。上层调度器负责独占检查、硬截止和异常清理。

## 独立原生会话

只有获得现场授权后，受信 Linux 宿主才可在主进程保护下执行下一段。使用新的私有输出目录及共享结算目录。受信 `approve` 必须复核本次动作、合同与调度凭据。不能用直接返回摘要的函数代替批准。

```python
result, result_pin = refs.run(
    target, cohort, private_output, shared=shared, grant=grant,
    grant_sha256=grant_pin, approve=approve, archive=archive,
    archive_sha256=package_pin, release=release, timeout_s=300,
)
```

宿主重新核对每个 Rank 未加载计算补丁，逐组执行两轮确定性生成，复核实际输入 ID、完整输出 token、停止原因和进程状态。若两轮不一致或输出不足两个 token，拒绝绑定。已确认引擎释放的失败照实结算。未确认释放时隔离并留待核查。原始 token、进程信息及租约只保存在私有目录。独立留存 `result_pin`，不得从待验文件自取可信摘要。

```python
catalog, references = refs.bind(
    catalog, cohort, result, expected_sha256=independently_retained_pin,
)
```

使用返回的目录与原始 `cohort["case"]` 进入[逐层状态审核](SWITCH_ASCEND_STATE.md)。将同一组 `references` 和 `cohort["prompts"]` 传给[运行器](SWITCH_ASCEND_HOST.md)。若已有不同参考、申请时使用了另一检查点或 CPU 测试记录，禁止覆盖。

离线复核运行 `python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_references_cases.py'`。覆盖本地分词、模拟流式结果、真实文件锁、重复样本、输出漂移、到期及释放失败。仍需独立原文和真机验收。
