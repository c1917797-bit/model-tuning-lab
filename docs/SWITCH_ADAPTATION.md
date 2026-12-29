# 适配完成后继续调优

[联合入口](SWITCH_JOINT.md) · [基线与接入判定](SWITCH_TRANSITION.md) · [迁移先验](SWITCH_JOINT_TRANSFER.md) · [长期验收](SWITCH_GOAL.md)

对照提交 `69665ee2c`。本轮以本地 CPU、留存配置、合成轨迹与隔离台账验证决策。没有加载 Qwen 权重，没有产生新的服务性能、质量或设备验收证据。

## 从接入请求回到规划器

在[已有本地配置](SWITCH_JOINT.md)上先跑一次 `joint plan`。如果出现 `review_integration`，查看输出目录的 `integration-request.json`。该文件冻结整个 case、两端配置、目标权重索引、控制配置、实现目录、选中 ID、覆盖节点、移除项和层数。重跑时从原输入重新计算。换硬件、权重、业务目标或实现后不能沿用旧回执。

- `resumable=true` 表示选中项由复用和配置或上游接口适配组成，可以提交验证材料。本地运行时改动仍须按 [Monkeypatch 交付](SWITCH_PATCH.md)审阅，禁止标成上游能力。新增组件、算子、移除项、未知适配类型不走此入口。
- 仅复用时也先检查布局可行性。新版本 `switch-baseline/v2` 要求 `admission_sha256`。旧版只绑定 case，换实现后仍可能保留旧基线，因此需要复审。没有合格的服务基线时只做离线诊断。
- 原目录中的 `mode`、被选项和估计工时保留。通过验证的项目列入 `integration.resolved`。不能把 `adapt` 改成 `reuse` 跳过组件差异，也不能用目录中的 `implemented=true` 代替证据。

下面的命令读取已经存在的本地材料。文件均留在私有目录。目录 PREP 中每个 JSON 对象都使用 [digest](../scripts/switch_trial.py) 计算结构化摘要，Python 源码使用原始字节 SHA-256。完整构造和错误示例见[临时 CPU 用例](../tests/switch_extras/switch_integration_cases.py)。

~~~sh
python -B scripts/switch_loop.py joint plan CASE.json --source-config OLD.json --target-config NEW.json --implementations CATALOG.json --out PENDING
python -B scripts/switch_adaptation.py CASE.json PENDING/integration-request.json PREP --author maintainer
~~~

[打包工具](../scripts/switch_adaptation.py)需要以下三份文件及接口所引用的源码。对启用 `state_probe` 的接入及所有服务适配，还必须提供[两份逐层明细](SWITCH_STATE.md)。下表中的摘要将从明细重算。打包工具不导入模型代码，不会自动审阅或覆盖原结果。

| 文件 | 需由受信采集方提供的内容 |
|---|---|
| bindings.json | `active` 为全部实际生效的实现 ID 列表，`checks` 按选中的适配 ID 建表，逐项核对覆盖节点。 |
| native.json | 目标模型原生短样本，含 arm、scope、request_sha256、runtime_sha256、input_sha256、run_sha256、stages。 |
| adapted.json | 同一目标模型、相同运行时和输入的独立短样本，另带 `binding_sha256 = digest([active, checks])`。 |

配置项包含 `delivery="configuration"`、`covers`、等于冻结基线的完整 `settings`。上游接口项包含 `delivery="upstream"`、`covers` 和按节点名列出的 `interfaces`。每个接口记录 `file`、`source_sha256`、`symbol`、`positional` 和 `keywords`。文件是 PREP 目录下的普通 .py 文件，symbol 支持普通函数或 Class.method。位置参数数目包括未绑定方法的 self。静态签名绑定不能证明动态分派、运行时已加载该对象或代码语义正确。

短样本分别使用 arm 为 native 与 adapted，scope 同为 offline 或 service。两端 request_sha256 是完整请求的结构化摘要，run_sha256 是各自采集原件的摘要。stages 精确包含 prefill、decode 两个对象，每个对象包含 output_sha256 和依层序排列的 layers 摘要数组。采集端应在计算摘要时同时编码阶段以及输出类别或层号、形状、dtype 和值，避免重复摘要。要求对应项精确一致，只适用于确定性短样本。任何偏差或缺失需独立检查，不能替代 GSM8K、LongBench-v2 和业务集。

打包成功后生成 `result.json`，等待独立人员核实源文件、真实启用路径、权重、原始采集与授权范围。审阅记录为 `review.json`，包含 schema 为 `switch-integration-review/v1`、reviewer、state 为 adopted、result_sha256、reviewed_on 和 review_by。作者和审阅人使用不同的小写标识，日期按 YYYY-MM-DD 填写。审阅只在有效期内接受。程序校验一致性，身份真实性仍依赖独立审阅流程。

~~~sh
python -B scripts/switch_loop.py joint plan CASE.json --source-config OLD.json --target-config NEW.json --implementations CATALOG.json --integration PREP --out CHECKED
python -B scripts/switch_loop.py joint plan CASE.json PROFILE --source-config OLD.json --target-config NEW.json --implementations CATALOG.json --integration PREP --out DIAGNOSIS
~~~

服务基线另从 CHECKED/transition.json 读取准入摘要并独立复核。只有相符的 service 证据才可加 `--baseline-evidence BASELINE.json`。质量失败进入 review_quality，全部目标满足则 keep_baseline。目标有缺口才继续联合搜索。已适配的服务策略还要求绑定到该运行时的原始采集目录。带接入身份的策略在 CLI 重建时必须再次提供接入输入，精确经验库与跨模型先验也检查实现身份。以上步骤不授予设备或部署权限。

## 预算约束与可选的卡时目标

在 case 中提供[估价参数](SWITCH_JOINT_CHECKS.md)。在 policy 中显式设置 `objective="pass_probability_per_card_second"` 启用[卡时策略](../scripts/switch_joint_rank.py)。省略该字段时按[过线概率](SWITCH_ACQUISITION.md)排序。两个目标均遵守实验次数、可支付的组合以及质量拦截。拟合后按批计算所有可选项的首轮概率，每组条件前瞻最多 12 项。按预算保留能完成验证的低成本组合。异卡数案例只用于离线规划，配对复采仍要求等卡。

有两次有效观测后，用多输出高斯过程估计 TTFT、TPOT、吞吐余量。单步比较过线概率除以卡秒。两步使用 [Dinkelbach 迭代](../scripts/switch_planner.py) 求预计过线概率与预计消耗之比。给定比率 λ，第一步通过时停止，未通过时只对可支付的后继比较条件过线概率减 λ 乘后继卡秒，允许放弃续测。用模拟抽样中的总过线概率和预计卡秒更新 λ。尚有多轮时滚动重算，最后一次机会依据新观测重算续测价值。先前估计开销单列在累计值中。输出字段包括 `pass_probability`、`continuation_probability`、`expected_card_seconds` 和 `expected_total_card_seconds`。

新策略首轮筛选通过即可停止推荐，成功后仍单独复采。筛选通过不授予发布资格。目标衡量每单位预计卡时达成门槛的机会，无法据此推断实际卡时节省或超出门槛后的业务价值。冷启动仍用特征启发式排序。

## 联合策略的跨模型时间留出

~~~sh
python -B scripts/switch_joint_holdout.py
python -B scripts/switch_memory.py --cross-model-holdout
~~~

[联合回放](../scripts/switch_joint_holdout.py)按目标实验日切分。仅使用实验和审阅均严格早于目标日期的历史。支持 `--before YYYY-MM-DD`、`--noise` 和收益比例门槛 `--cost`。混合流量记录需要用可重复的 `--case PRIVATE.json` 提供符合原摘要的输入，缺失时迁移策略弃权。对已记录的同一候选，分别比较零迁移预测收益 0、最近邻及实际排序器的校准先验。质量失败不参与数值误差，若建议尝试后被拒、输出不匹配或收益不高于门槛，计作一次负迁移。报告各自覆盖率、弃权、MAE、尝试和负迁移率，以及三方共同样本上的 MAE。混合流量的窗口卡秒排除预热、启动和释放。完整卡时、接入工时和不同搜索策略的首次达标成本不能由孤立的历史配对推断。

## 本轮复核

仓库主检查 203 项、CPU 专项 199 项通过。51 项针对性检查为 CPU 套件的子集。维护者规则路由 14/14，对照主分支无退化。原有两份实验仍待独立审阅。本轮未向正式经验库写入模拟数据。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_*.py' -k switch_holdout -k switch_transition -k switch_integration -k switch_budget
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_*.py'
python -B -X utf8 scripts/verify_main.py
~~~

- [接入反例](../tests/switch_extras/switch_transition_cases.py)覆盖换权重、卡数、目录、实现、服务基线。旧版待审报告无法区分不同目标，旧基线可错误批准另一实现。现在缺少证据继续待审，输入漂移或不满足约束时拒绝。
- [卡时反例](../tests/switch_extras/switch_budget_cases.py)中剩余 520 估计卡秒。截断前保护两项各 258.432 卡秒的候选后，两步都可执行。另一单步样例中，原选项为 0.21875 / 344.576，新目标选择 0.203125 / 258.432。两者只是预测分数。另用小规模穷举核对求解器。
- [临时台账回归](../tests/switch_extras/switch_holdout_cases.py)覆盖同日、晚审、未来、权重别名、旧实现、负例、重复证据和缺失流量。现有仓库中符合联合回放的已审实验为 0，通用留出另有 8 条全部弃权。两种口径不能合并，误差与节省卡时均无法估计。
- 按[三条复现命令](SWITCH_JOINT.md)重新生成并回放。三个清单共 38 个文件摘要一致。下表给出同一检出环境中的 report.json 原始字节 SHA-256。

| 对照 | 结果 | 摘要 |
|---|---|---|
| 留存的 Qwen3.6-27B 与 Qwen3.8-27B 配置 | 仅 transformers_version 从 4.57.1 变为 5.8.0.dev0，仍需 model 和 graph 接口证据，未生成算子 | `51b3e1234cc757a04c6b05c7a6c6f7666318266e7e675e927561be972edfbd82` |
| 合成通信轨迹 | 27 个可行候选，建议配置变更 | `b138ea29ddeeb8bdf3280b49a5cc259d2a9287d78c7062ab869e1a3bcdbf4d42` |
| 合成计算轨迹 | 27 个可行候选，CPU 示例插件激活与回退 | `0d2f40263495e753b32c4e55471b5fa31bb1e5b2096eade44d2fa560547064b5` |

示例插件 zip 的 SHA-256 为 `16d23f5693e9c04381c681847a5cf1e3b159e6016be81431af8cf68da091d9a4`。与上一轮相同，`npu_candidate=false`。本轮只修改离线决策、回放、测试和说明，未引入新的运行时改动。

后续版本增加[短样本采集](SWITCH_STATE.md)、[实际人时核算](SWITCH_ONBOARDING.md)和[实验卡秒复核](SWITCH_ACCOUNTING.md)。实际 checkpoint、官方镜像和插件生命周期仍须核对。服务端性能、精度、逐进程激活、卸载恢复与资源释放仍待单独授权。
