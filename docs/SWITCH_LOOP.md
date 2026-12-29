# 在 cch910 上验证模型切换

只做上卡前开发时使用 [P0 离线闭环](SWITCH_P0.md)。它独立于下方的设备流程。原有 `plan` 仍使用已审核目录，`p0 prepare` 可对支持的源码模式生成候选并运行 CPU 检查。

## 每次换模的指定性能测试

在仓库根目录运行 `python -B -X utf8 scripts/switch_loop.py joint rewrite inspect`。按[原始 query_rewrite.jsonl 协议](../benchmarks/query_rewrite/README.md)核对文件摘要和两组对照的待测项。此步在本地执行。以下设备操作均须另获授权。

固定 Batch 1、5、8、16，每档每臂每轮保留 357 行原始顺序和重复请求。主测前 320 行，另测最后 37 行。末批补位不算新增样本。先比较新模型优化版与原生版，合格后重新计时，与老模型最优版比较。用 `joint rewrite report` 复核两组各自的主测和补测回执。缺失项标记未测。下文的接入检查、筛选、在线并发及独立精度测试分别记录。

先读 [AGENTS.md](../AGENTS.md) 和 [主机准入规则](../.agents/skills/chicaihong01-host-maintenance/SKILL.md)。本流程用 AWMCP 的宿主机动作传送经过核对的脚本和计划，凭据只进入连接器验证字段。代码没有远程凭据、固定 peer 或申请生产权限的能力。

## 从模型到实验

参见[三个算法和真机排序示例](SWITCH_ALGORITHMS.md)。

1. 用本轮拓扑解析 cch910/ma，确认直连、设备映射、仓库、所有者、锁、运行时、活动作业和剩余窗口。按设备管理员的授权使用本轮 MAIN 入口。控制面超时先查原日志和 owner，禁止盲目重发。
2. 在控制端使用 Python 3.10+ 和 `pip install -e ".[switch]"`。从模型目录取原始 config.json，分别计算权重索引、tokenizer.json 的 SHA-256。不要复制权重。示例配置指向仓库同级私有目录 `switch-device-910/qwen36.json` 和 `qwen38.json`，缺少材料会拒绝执行。路径改变需重建计划。目录版本和索引摘要不能代替所有分片的字节校验。
3. 核对 [投影案例](../configs/switch_cch910.json) 或 [整模案例](../configs/switch_engine.json)。候选由维护者审定，示例小时数是估计值。脚本根据配置提取组件及其变化，在互斥、交互成本、复用条件下求 0-1 精确覆盖。模型词表及视觉等组件的兼容性仍需专项检查。此处复用 K/V 是允许进入既有实现测试的条件，不能证明所有组件均已执行。
4. 运行 `switch_loop.py plan`。计划冻结注册表实际命中的 Skill 及其内容摘要，并执行历史阻断检查。Skill 是操作规则，Python 负责运行其中已实现的检查。切换方案不会执行 Markdown 或报告内的任意命令。
5. 用原生调度器逐阶段运行，保存每个原始 JSON、对应的同名前缀 `-proof.json` 和主机端 owner 记录。原始数据留在 Git 外。控制端重算选择和收益，失败保留，证据不足进入复核。
6. 用 `switch_record.py` 先预览，再显式登记到实验目录。新增记录由 skill_evolution 和 lesson_review 读取为待审经验。采用新规则前由维护者复核，补正例及相邻反例，核对摘要和历史回放。不会自动把一次测速写成下一模型的通用规则。

## 计划和复核

在仓库根执行，下面的 OUT 为本轮私有目录。切换模式时使用独立目录。终端打印的计划摘要需通过可信渠道核对。

~~~sh
python -B scripts/switch_loop.py plan configs/switch_engine.json --out "$OUT/plan.json"
python -B scripts/switch_loop.py observe configs/switch_engine.json "$OUT/plan.json" "$OUT/target.json" --source "$OUT/source.json" --out "$OUT/update.json"
python -B scripts/switch_record.py configs/switch_engine.json "$OUT/plan.json" "$OUT/source.json" "$OUT/target.json"
# 复核后给上一条命令追加 --register exp-YYYYMMDD-unique-name
python -B scripts/skill_evolution.py --json
python -B scripts/lesson_review.py --json
~~~

投影测试将案例改为 `configs/switch_cch910.json`，只传一个原始回执，省略 `--source`。服务请求模式独立使用 [服务说明](SWITCH_SERVICE.md)。服务模式先收两组实际观测再拟合，终止、错误或没有可用候选时停下复核。

## 申请卡之前

先运行[完整 CPU 测试](../tests/switch_extras/README.md)，检查计划可回放。设备端在以下命令上追加 `--check-only` 可检查镜像、脚本清单、配置、索引、分词器、分片头、张量范围和输出位置，目标阶段还会验证源回执、计算第一个批量。它不会向 MAIN 申请卡。正式入口重复这些检查。分片范围校验无法发现文件中段的数据损坏。当前两阶段各验证自己的模型，可在排队前直接调用 `switch_admit.checkpoint(path, plan[side])` 提前检查两套文件。

**算子候选**使用独立的 `mode=operator` 和相同的 plan 命令。保留架构配置和候选清单，增加 `operator` 对象，填写已选实现 ID `implementation`、算子名 `name`、原始计划路径 `campaign`、对应的 `scoring_revision`（3ed2864 或 ba2de6e）、可选原始测量路径 `report`，对已有实现还要给出归因文件 `profile`。将上述文件名对应字段与各自的 SHA-256 写入 `sha256` 对象。控制器调用维护者已有的独立计分检查，结果分为阻断、需要测量、继续审查构建和参考输出三类。报告内容与性能归因仍需复核。此模式没有任何上卡、代码生成和执行权限。若选到 new，先通过独立验证并更新实现清单，不能拿未构建的候选跑整模。

## 设备端入口

只有获得本轮真机授权后才可通过已核对的 AWMCP 路由，在专用目录中放入计划及同一提交的 switch_admit、[switch_weight_files](SWITCH_WEIGHTS.md)、switch_release、switch_engine、switch_trial、switch_projection、switch_planner 七个 Python 文件。核对完整内容需要预先冻结两端分片摘要。主机包装器仅支持本次固定的镜像清单和入口。主机仍须独立检查实时调度、所有权、空闲进程与插件路径。每个 stage 唯一，先确认前一轮 owner 退出。以下是对实测所用 MAIN 命令的可复用封装，实测通过临时启动器发起。

~~~sh
python3 -B switch_admit.py --owner "$MAIN" --config "$LEASE" --stage mst-source-UNIQUE --image "$IMAGE" --plan plan.json --plan-sha256 "$PIN" --model "$SOURCE" --out source.json
python3 -B switch_admit.py --owner "$MAIN" --config "$LEASE" --stage mst-target-UNIQUE --image "$IMAGE" --plan plan.json --plan-sha256 "$PIN" --model "$TARGET" --source-report source.json --out target.json
~~~

投影用另一个计划，在单卡准入下传 `--card 2 --source-model "$SOURCE" --model "$TARGET"`，不传 image 和 source-report。2 是本次实测用卡，实际按授权选择。包装器只发起一次，队列占用、计时超限、驱动异常、证据不全均须检查原始回执。不要覆盖旧记录。

## 如何判断结果

- **投影**固定 64 次 64 行 GEMM，每次处理相同维度的真实 BF16 K/V 权重，输入为固定种子激活。计划的 rows 字段在 v2 表示每组同步次数，64 为基准，不能和 v1 的行分块混用。计时包括下发、同步和结果拼接。每种配置预热 3 次，正反序交替 8 次，要求每个 BF16 位相同。
- **整模**用固定 8 个短算术输入，TP4 BF16、eager、无前缀缓存、温度 0。比较把同一组输入逐条送入 generate 和每次按 2、4、8 条分组送入。每臂预热 1 组，正式测 4 组，顺序交替。检查同模型内的输入和输出 ID 摘要及参考答案。不同模型的分词器各自核对。报告 `对照耗时中位数 / 候选耗时中位数 - 1`。该比值含调用次数变化，不代表单请求延迟、生产 QPS 或算子增益。
- **决策**使用多任务高斯过程联合拟合有符号余量，按两步内有一次达标的模拟概率排序，每次仅执行首选。投影用源模型收益和同步频率做回归特征，目标测量参与下一次预测。整模用源配置对应收益做先验，目标结果同时更新回归和下一轮高斯过程。小样本下概率仅用于选实验。任何质量失败都不能用收益抵消。脚本不发布服务。
- **算子生成**按 [算子工作流](../.agents/skills/ascend-operator-optimization/references/cannbot-workflow.md) 检查真实缺口。已有可执行源码且剖析定位到热点时，可进入 CannBot 的候选实现、构建、独立数值验证和实机评价。只有接口没有基准实现时，要先给出可信参考和构建适配器。精确覆盖选中 new 并不产生可运行二进制，当前控制器不自动启动生成器。新候选经过逐卡激活、回退和独立整模对照后才可以登记收益。

参见 [可选 CPU 验证](../tests/switch_extras/README.md) 和 [模型切换五层证据要求](QWEN_MODEL_SWITCH_TESTING_LESSONS.md)。
