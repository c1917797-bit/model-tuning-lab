# 大模型换模后派发一段固定批验证

[模块](../scripts/switch_large_dispatch.py)供已有授权流程的本地 Python 调用者使用。先完成[模型接入](SWITCH_LARGE_PAIR.md)。所有工单、权重、报价、回执和审核原件留在私有目录。默认没有设备动作。

## 冻结审核输入

使用原始 `case` 和 `catalog`，包括两边准确的版本、权重、分词器及审核过的布局。不要预填报价册、画像或筛选租约摘要。按 [query_rewrite 原始协议](../benchmarks/query_rewrite/README.md)冻结 357 条原文、固定 Batch 1, 5, 8, 16。每档独立核对前 320 条主测和后 37 条补测。

审核方提供私有对象 `review` 和独立留存的 `review_sha256`。对象摘要使用 `switch_trial.digest`。各字段含义如下。

| 字段 | 内容 |
|---|---|
| `schema`、`scope` | `switch-large-dispatch/v1`、`offline_engine` |
| `case_sha256`、`catalog_sha256`、`workload_sha256` | 原始工单、实现目录和 `joint rewrite inspect` 中的固定负载摘要 |
| `hardware_sha256`、`old` | 实际硬件绑定及同硬件的旧模型工单，旧工单的 baseline 必须已有独立最优性证据 |
| `old_best`、`new_native` | 各自的 `runtime_sha256` 与 `batches`。旧最优另有原件摘要 `evidence_sha256` |
| `candidates` | 每项为 `config`、`runtime_sha256` 和 `batches`。候选的运行时标识要与原生臂可区分 |

`batches` 是[报价协议](SWITCH_REWRITE_COST.md)的四档费率数组。程序从本地清单、配置和真实编码长度生成每臂的身份、卡数、停止规则、容量结果和价格绑定。CPU `old_native`、默认占位运行时或无标签原文都不能证明旧最优和精度。

## 先报价，再复核原始筛选

对受支持的 27B 工单，先在 `max_trials` 内核对设备总数、重复权重开销和全部固定批的令牌峰值，再按 `max_candidates` 保留多种配置。单前端和显式启用的外置 DP 分开筛选。每次接续、报价及排序都在相同的受限参数范围内，按独立筛选集的长度重新估算所选配置。[排序](../scripts/switch_large_rank.py)、[试验](../scripts/switch_joint.py)和[采集前的独立复核](../scripts/switch_joint_evidence.py)共用同一筛选逻辑。完整 27B 目录与报价册绑定后，三处都只使用相同的候选集合。独立诊断和未计价搜索仍按普通参数范围枚举。任何超出原试验范围、改变设备数、缺少或重复的配置都会中止对应流程。报价册仍须通过原有的逐臂身份、计划、价格和预算核验。

两个可复现的失败案例见[容量和排序测试](../tests/switch_extras/switch_large_search_cases.py)。四卡对照只留一个名额时，先保留两卡方案会挤掉 TP2×DP2。试验上限为一时，通用搜索先尝试图模式，而固定批要求关闭图模式，原来的独立枚举会漏掉已报价的 512 分块方案。修复保留试验上限和禁用条件，不额外发起测量。另用[双前端报价回归](../tests/switch_extras/switch_ascend_target_cases.py)从真实报价计算代码进入采集前检查。该夹具使用合成画像和测试费率，在引擎激活前停止。

在仓库根目录将 `scripts` 加入 Python 模块搜索路径。下列变量由可信本地运行器持有。

~~~python
import switch_large_dispatch as dispatch

inputs = dict(source=old_dir, target=new_dir, case=case, catalog=catalog,
              review=review, review_sha256=review_pin)
job = dispatch.prepare(**inputs)
screen_case, reserves = job["screen_case"], job["reserves"]
~~~

按[联合流程](SWITCH_JOINT.md)使用 `screen_case` 和 `reserves`。原工单保留在三臂计划内，报价册摘要只加在筛选工单。使用独立固定批画像时，将其已核实的摘要设为筛选工单的 `rewrite_profile_sha256`。如启用逐轮结账，按原流程绑定 `screen_allocation_sha256 = digest(screen_allocation["header"])`。若确需接口适配，分别用 `integration` 和 `screen_integration` 交付绑定两份工单的审核原件。

~~~python
screen = dict(tuning=dict(profile_dir=profile_dir, policy=policy, receipts=screen_receipts))
handoff = dispatch.replay(**inputs, **screen)
~~~

需要时在 `screen` 传 `profile_sha256`、`screen_allocation`、`screen_allocation_sha256`。最后一个值为整本筛选租约的外部摘要。画像须来自已绑定的 capture 或 rewrite 回放。裸 CSV、合成画像、缺少校准通过的末次候选、质量否决或不同的运行时都不能继续。只有原始联合决策摘要、筛选赢家和剩余四段报价同时一致，才返回 `plan`、`price`、`decision` 和 `limit_ns`。实际派发时会重算，不能传入已保存的赢家。

## 审核并仅派发下一段

[总账](SWITCH_REWRITE_TASK.md)须绑定上述完整决策，提供 `task_manifest`、独立的 `task_sha256` 和 `screen_ledger`。按原协议补上既有 `receipts`、`ledger` 以及失败和前次结算信息。只有获准的本地控制器才能调用下式。

~~~python
receipt = dispatch.collect_next(**inputs, **screen, **accounting,
                                authorize=authorize, factory=factory, audit=audit)
~~~

授权方须独立核对旧最优原件、模型身份、质量前置条件、历史否决、真实画像和筛选来源、费用、设备许可及本次分区，逐项核对请求中的摘要。仅允许返回与已批请求完全一致的独立摘要。禁止用固定真值或无条件回显请求摘要代替审核。代码无法认证签发者或证明外部记录完整。

原[采集适配器](../scripts/switch_rewrite_engine.py)重新核账并核实每次激活、逐 Rank 时序、释放和时钟。第一次派发仅执行新模型主测，依次完成补测及换代两段。仍须独立复核[三臂质量](SWITCH_LARGE_PAIR.md)。任何一段的完成都不授予部署或训练资格。

本地专项使用临时小模型和合成时钟，正向委托在引擎边界隔离。运行 `python -B -X utf8 tests/switch_extras/switch_large_dispatch_cases.py -v`。
