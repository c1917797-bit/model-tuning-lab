# 从两套模型接续旧端基线

首次将 A 切换到 B 且没有[可比历史](SWITCH_ASCEND_INCUMBENT.md)时，从[未计价接入工单](SWITCH_ASCEND_ONBOARD.md)开始。下面的步骤自动筛旧端候选、重建独立输入、准备两臂合同和复核已付费用。授权来自用户与调度方。工单和短测都不能证明哪一臂更快。

## 第一步，自动生成候选与独立输入

先按[双端实现参考](SWITCH_ASCEND_AUX_REVIEW.md)得到私有的 `unpriced-with-references.json` 和它的规范摘要。若从历史工单恢复，使用当时独立记录的摘要。以下命令使用本地文件，不启动引擎。路径变量的含义同接入流程。输出必须是独立私有目录的新文件，代码目录、模型目录和镜像目录均不可写入。

~~~sh
python -B -X utf8 scripts/switch_ascend_control_bundle.py "$OLD" "$NEW" \
  --draft "$PRIVATE/unpriced-with-references.json" --draft-sha256 "$DRAFT_PIN" \
  --screen-paths "$PRIVATE/screen-paths.json" --rootfs "$ROOTFS" \
  --out "$PRIVATE/source-preview.json"
~~~

[准备入口](../scripts/switch_ascend_control_bundle.py)复核双端配置、已固定的分片清单、四张参考表和镜像源码。重新对 357 条原文分词、重算容量搜索，并用 A 自己的分词器从独立训练题中构建 30 个短测输入。没有审核原件或硬件身份时返回 `review_inputs`，退出码 3。此时只有待审核的选择、输入、镜像与软件包身份，不产生计划、可执行合同或设备许可。

### 怎样选择第一个待测配置

[候选选择](../scripts/switch_ascend_control_pick.py)复用两侧各自的真实分组和容量筛选结果。相同的模型输入长度按物理行保留，尾部的填充也必须计入。比较实际传给引擎的参数，忽略只变批次或并发标签的等效组合。对同一引擎设置只保留一份。

令单条输入长度为 L、分块阈值为 C。开启分块时每组取组内最大 `ceil(L/C)`，关闭分块时取 1。各档分别求和。该量给出无缓存、无抢占、忽略对齐和额外停顿时提交整组 Prefill 所需的最少调度轮数。用精确分数先最小化四档主测相对基线的最坏比例，再比较比例之和、改动字段数和预计显存余量。相同分值用稳定摘要打破平局。尾部只校验覆盖，不能参与速度排名。这个规则只决定优先测哪一项。取得真实 Profiling 后继续走[联合优化](SWITCH_JOINT.md)。

容量可行仍可能无法在当前运行器执行。默认同步 V1 每次只创建一个前端。0.30.0 的 `v1/engine/llm_engine.py` 第 75 至 86 行在关闭多进程前端时为多 DP 建立进程组。`config/parallel.py` 中的 `stateless_init_dp_group` 需要所有 DP 前端到齐。用 TP 或 PP 的工作进程数替代 DP 前端会导致初始化等待。多 DP 候选保留在 `capacity`，并在 `deferred` 中给出 `dp_frontends_required`，可在[外置 DP 模式](SWITCH_ASCEND_REPLICAS.md)下单独选择和核验。同步运行器还会拒绝继承的 DP 组规模或 Rank 漂移、低于序列数的令牌预算、关闭分块但预算不足整段上下文，以及大于上下文上限的分块阈值。

### 两个 27B 版本的实际离线复核

对[固定版本](SWITCH_ASCEND_ONBOARD.md)使用原始分词器、BF16 清单、0.30.0 镜像和 TP4 的规划工况。每端 768 个组合中有 19 个通过容量筛选，其中 7 个需要多 DP 前端，1 个与基线对应同一引擎。每端均剩 11 个不同候选。两侧各自核对得到下表。

| 静态调度轮数下界 | Batch 1 | Batch 5 | Batch 8 | Batch 16 |
|---|---:|---:|---:|---:|
| 分块 1024，主测 320 行 | 756 | 175 | 115 | 64 |
| 分块 1024，补测 37 行含填充 | 86 | 21 | 15 | 11 |
| 分块 512，主测 320 行 | 1440 | 323 | 210 | 116 |

首选候选保留分块 1024、每步预算 16384、TP4、DP1、PP1，KV Cache 从 16 GiB 调至 8 GiB。主测轮数下界不变，预计单卡余量从约 20.45 GiB 增至 28.45 GiB。此处采用工单硬件假设。实际峰值、缓存容量、抢占、前向正确性、吞吐、延迟和卡时仍待单独实测。独立复核与物理卡身份仍待确认。

## 第二步，复核后生成合同

在第一步命令中补充 `--review "$PRIVATE/decision.json" --review-sha256 "$REVIEW_PIN" --hardware-sha256 "$HARDWARE_PIN"` 并更换 `--out`。复核决定必须覆盖同一份审核包的四项，硬件摘要必须独立取得。程序重新读取两个权重目录各一次，重建源端计划，重复使用这次扫描生成的清单准备两个合同。原生与候选只加载 A。方向翻转时清单、输入和布局证明一起翻转。退出码 0 表示 `review_calibrations`，仍须审核短测、分配与截止时间。真正执行每臂时按[校准流程](SWITCH_ASCEND_CALIBRATION.md)重读权重、重建合同并与调度凭据核对。

将输出记为 `bundle`。每臂使用 `bundle["cohort"]`、`bundle["cohort_sha256"]`、`bundle["plan"]["preflight"]["profiles"]["old"]` 作为校准的 cohort、独立核对后的输入摘要和 old。对应合同的 `source_config` 给出 config，原生为 None。独立授权需要绑定各自的 `contract_sha256`。手工复核与原件格式见[旧端对照流程](SWITCH_ASCEND_CONTROL.md)。

## 第三步，原件回放与统一预算

[接续入口](../scripts/switch_ascend_control_resume.py)只读复核。将 `scripts` 加入 Python 搜索路径，传入审核方独立固定的摘要和两次校准加正式配对可用的总卡纳秒。其他任务或失败已付费用必须先从外部预算扣除。按臂名提供已结清的原始结果及其独立摘要。

~~~python
import switch_ascend_control_resume as resume

inputs = dict(bundle=bundle, expected_bundle_sha256=bundle_pin,
              limit_card_ns=pair_limit, results=results, result_pins=result_pins)
report = resume.assess(**inputs)
~~~

| 动作 | 下一步 |
|---|---|
| `check_missing_receipts` | 按 `missing` 核对在途作业和共享账本。缺结果不能推断未运行、已释放或可以重试 |
| `review_captures` | 独立检查 `subject` 的计划、队列及两份原件。复核方增加 `reviewer_sha256` 并独立固定整份 selection 的规范摘要 |
| `stop_budget` | 保存实际费用和缺口，不启动后续阶段 |
| `review_comparison` | 复核正式两段的需求和剩余额度，申请新的独立分配 |

取得复核结果后用 `resume.assess(**inputs, selection=selection, selection_sha256=pin)` 重放。正式两段总需求加两次已结清短测必须不超过总额。只有在外部许可、现场独占、硬截止、卡时和清理都已核实后，受控调度进程才可调用 `resume.run(source, target, folder, **inputs, selection=selection, selection_sha256=pin, grant=grant, grant_sha256=grant_pin, shared=shared, approve=approve, archive=archive)`。新分配不能大于剩余额度或小于正式报价。随后按[旧端选择器](SWITCH_ASCEND_INCUMBENT.md)重放已结清的原件。未达各档一致胜出的门槛，保留失败边界，不能宣称已取得旧最优。

结清后将同一组 `inputs`、`selection` 和 `selection_sha256` 作为 `control_state` 传给[换模接续器](SWITCH_ASCEND_HANDOFF.md)，继续核对新模型三臂合同。回退时弃用新工单和依赖它的报价，在原提交复核历史原件。程序不改镜像、框架或模型文件，不安装优化补丁，无法通过回退免除已产生的资源费用。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_control*_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_framework_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_sync_cases.py' -v
~~~
