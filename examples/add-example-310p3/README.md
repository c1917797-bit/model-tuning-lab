# 在 Ascend 310P3 上复现 add_example 优化

**优化新算子**可直接用[首轮对照模板](../aclnn-quickstart/README.md)。以下为历史实测，保留当时评测口径。

[主机调度与同步优化报告](host-sync/report.md) · [实测 C++ 代码与接入](host-sync/README.md)。后续四组独立对照未复现切块带来的整体事件降幅，五尺寸均值变化为 +0.36%。固定同一优化算子后，复用执行器并在普通流同步前有限轮询，设备常驻输入的主机调用均值在两批各下降约 61%。含传输的快速同步与复用降幅约为 10% 和 12%。这些指标分别计时，不能与下文的历史分数合并。

本例对两个同形状的 FP32 张量做逐元素加法。只改主机侧切块，保留 8 核和双缓冲。入选方案通过了 CannBot 的复测判定，五种尺寸的等权平均时延从 **53.648 µs 降到 47.119 µs**，下降 **12.17%**。正式得分 **79.7458**，未达到 85 分目标。评估预算耗尽后流程结束。

[完整中文实验报告](skill-verification-report.md) · [Full report in English](skill-verification-report.en.md) · [结构化实验记录](../../.agents/experiments/exp-20261217-add-example-310p3.yaml)

## 先看改动

| 文件 | 用途 |
| --- | --- |
| [enable-310p.patch](enable-310p.patch) | 给上游源码补上 310P 的主机注册。由实测基线与上游文件的差异重建，两版都使用。 |
| [winner.patch](winner.patch) | 实测的入选补丁。仅优化版使用，只改 `op_host/add_example_tiling.cpp`。 |
| [campaign.json](inputs/campaign.json) | 实验封存的设备、输入、原始计分锚点、目标和预算。 |
| [evaluate_add.py](inputs/evaluate_add.py) 与 [runner_add_example.cpp](inputs/runner_add_example.cpp) | 每个尺寸预热 3 次，以 20 次 ACLNN 第二阶段调用的事件时延均值计时，最后一次输出与 CPU 逐元素比较。 |
| [profile_adapter.py](inputs/profile_adapter.py) 与 [profile_runner.cpp](inputs/profile_runner.cpp) | 原始独立采集适配器。正式评测通过后，对同一安装版本单独运行 msprof，按尺寸去掉预热，统计中位数。 |
| [reproduce.py](reproduce.py) 与 [SHA256SUMS](SHA256SUMS) | 新增的复现工具与归档校验清单。可离线核对文件，也可在隔离设备上做一轮基线与优化版对比。 |

只有元素数能平均分给 8 核，每核元素数为 16 的倍数且在 1 至 8192 之间时，FP32 分支才设 `tileNum=1`。双缓冲下每核循环从 16 次减到 2 次。1048576 元素仍走原路径，不能把这个尺寸的时延变化归功于切块。详见[采集方法及失败案例](../../.agents/skills/ascend-operator-optimization/references/standalone-310p3.md)。

## 1. 无设备检查

从本仓库根目录执行，使用 Python 3.9 或以上和 Git。第一条命令不需要 CANN、NPU 或网络。若要复算报告中的九次得分和平均时延，在安装仓库测试依赖 PyYAML 6 后运行第二条命令。

```bash
python3 -B examples/add-example-310p3/reproduce.py
python3 -B -m unittest discover -s tests -p test_add_example_reproduction.py
```

准备 [ops-transformer](https://gitcode.com/cann/ops-transformer) 的本地 Git 仓库。已有包含指定提交的完整副本时，直接指定 `SOURCE`。以下命令使用新目录。

```bash
export CASE="$PWD/examples/add-example-310p3"
export WORK="$(mktemp -d)"
export SOURCE="$WORK/ops-transformer"
git clone --no-checkout https://gitcode.com/cann/ops-transformer.git "$SOURCE"
git -C "$SOURCE" cat-file -e '8fc72845036185b5b24fc6769a7e87c924301421^{commit}'
python3 -B "$CASE/reproduce.py" --source "$SOURCE"
```

工具从上述提交读取两个主机侧文件，在临时目录依次应用补丁并核对实测源码的 SHA-256。它不修改指定源码目录。若核对失败，先检查提交与换行格式。上游源码遵循其仓库中的许可证。

## 2. 在 310P3 上对比两个版本

**此步会安装两次自定义算子，最后保留优化版。** 使用可丢弃的独占 Linux 容器，准备足够存放两份源码及构建产物的空间。原实验使用 Ascend 310P3 设备 0、CANN 9.2.0，驱动报告版本 26.2.rc1。确保容器内设备 0 可用，已加载 CANN 环境，并已安装上游构建依赖、g++、Git、Python 3 和支持 PipeUtilization 的 msprof。请勿在共享推理环境中执行。

原采集器固定读取 `/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer`，计时程序会查找最新的自定义算子库。请在干净的 OPP 环境中运行，避免其他厂商的 `libcust_opapi.so` 干扰。若工具链路径、芯片或格式不同，应单独适配并重新验证。

```bash
# 沿用上一步的 CASE、WORK、SOURCE。RUN 必须是全新、独立且路径无空格的目录。
export RUN="$WORK/pair"
command -v msprof
npu-smi info
python3 -B "$CASE/reproduce.py" --source "$SOURCE" --install-pair "$RUN"
```

工具从锁定提交创建两份独立副本，分别应用平台补丁和平台加优化补丁，执行 `bash build.sh --pkg --soc=ascend310p --ops=add_example` 并安装。基线安装后，工具编译独立采集程序，只在 `$RUN/inputs` 副本中更新采集程序和适配器的哈希。原始配置保持不变。遇到失败请保留现场，用新目录重试。恢复基线可在隔离环境中重新安装基线目录的构建包，或销毁实验容器。

| 新运行的产物 | 如何核对 |
| --- | --- |
| `$RUN/baseline.json` 和 `$RUN/winner.json` | 各自的临时 ID、源码与安装包哈希、五种尺寸时延及对应证据哈希。 |
| `$RUN/workflow/crc-campaign/reports/<id>-1.json` | 五个用例均应通过精度检查，计分时延取自未开启采集的调用。 |
| `$RUN/profiles/<id>-1/summary.json` | 核对报告哈希、设备、CSV 哈希和每组样本数。原始 CSV 与日志在同目录的 `capture-*` 下。 |

每个版本采集 115 条任务，去掉每组 3 次预热后保留 100 条。程序输出每个尺寸的时延变化率，负值表示变快。对比前检查实际加载的主机切块库和安装路径，单看设备目标文件哈希不足以证明主机侧改动生效。**这次双版本对比只检验方向，不能代替多轮复测或产生官方验收结论。**

## 3. 复核历史结果或重新搜索

原实验由官方 [CannBot](https://gitcode.com/cann/cannbot) 提交 `ba2de6e5e30f4512d970974feb4aac7db410c878` 的 `kernel-target-driven-rsi` 工作流执行。该版本的 standalone 分支会跳过内置采集。原实验未修改官方插件，改由项目适配器逐轮采集。9 份有效报告对应 9 次采集，另有 1 次链接失败。初次试采单独统计。

- 原实验按 3 份基线报告和 2 份入选报告计算描述性均值。复测判定只取第 2、3 份基线与两份候选 3 报告，保守增益为 2.6591 分。复现时保留测量波动，不能保证得到同样的绝对时延。
- 若要重新搜索，使用新目录中的已编译 `inputs/` 副本和只应用平台补丁的基线，按[工作流指南](../../.agents/skills/ascend-operator-optimization/references/cannbot-workflow.md)重新封存参考并启动新任务。将 `inputs/`、`profiles/`、`workflow/` 放在同一根目录下，事先建好 `profiles/`，把工作流的运行根目录设为 `workflow/crc-campaign/`。不要把本工具的对比目录当作能继续搜索的工作流状态。
- 校验封存目标和报告时指定 `--scoring-revision ba2de6e`。计分锚点为原始时延的 70%，本例目标时延为原始时延的 35%。更换锚点或评分版本后分数不可直接比较。
- 仓库保留报告、源码、补丁、复现方法和关键证据哈希。原始采集包、运行日志、可执行文件和访问配置留在仓外。新运行不依赖这些历史文件。
