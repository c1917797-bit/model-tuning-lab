# 从模型源码提取接入任务

在仓库根目录运行以下命令。精确覆盖使用 switch 依赖，CPU 测试还需要 PyTorch。

~~~sh
python -B scripts/switch_graph.py examples/switch_graph/modeling.py examples/switch_graph/catalog.json
python -B -m unittest discover -s tests/switch_extras -p switch_graph_cases.py -v
~~~

[示例](../examples/switch_graph/modeling.py)以 16×8 的 FP32 输入为起点。两路投影分别得到 16×64 的 gate 和 up，接着计算 SiLU(gate) × up，再投回 16×8。脚本提取 5 个节点。用[教学目录](../examples/switch_graph/catalog.json)的估计工时计价，分别复用激活和乘法需要 5 小时，组合方案含适配费用共 4.25 小时。将 fuse 与 down 的交互成本改为 null 后，两个实现不能共选，求解器改选 5 小时的方案。这些数字只用于验证算法，不代表实际研发节省。

## 接入步骤

1. 在 [架构检查](../.agents/skills/ascend-architecture-fit/SKILL.md)中确认目标 checkpoint 和执行栈。优先从实际 worker 导入位置找到待分析的模块源码。调用 `inspect_forward(model_path, class_name, inputs, dtype, config_path=None)` 读取局部图和文件摘要。检查函数不导入模型、不调用 forward、不执行模型提供的 Python。
2. 由[源码定位](../.agents/skills/ascend-source-map/SKILL.md)核对实现、形状、精度、代价来源与禁配组合。目录绑定源码和可选配置的 SHA-256，统一换行到 LF。更新源码后需重新评审。reviewed 及 evidence 是维护者提供的声明，程序不能鉴定评审真实性。
3. 调用 `analyze(model_path, catalog, config_path=...)`。catalog 可以是字典或 JSON 文件。程序把目录映射到匹配的具体节点，再调用已有的 `switch_planner.cover` 做精确覆盖。检查 plan、gaps、framework_tasks、generation_tasks。没有可验证覆盖时 plan 为空，不能开始生成。
4. framework_tasks 给出源行、接入口、依赖、输入边界、实现与技能责任。reuse 仍需核对运行栈，adapt 需要适配代码，new 需要实现。只有符合约定的 SiLU 乘法子图能交给 [生成器](../scripts/switch_codegen.py)。生成后还要完成激活证明、对照、质量和回滚检查。

以下片段在仓库根目录使用，输出目录须为新的工作区目录。生成包默认关闭。

~~~python
import sys
from pathlib import Path
sys.path.insert(0, "scripts")
from switch_graph import analyze
from switch_codegen import generate, verify
from switch_rewrite import verify_rewrite

example = Path("examples/switch_graph")
report = analyze(example / "modeling.py", example / "catalog.json")
for task in report["generation_tasks"]:
    package = Path("gate-" + task["graph_sha256"][:12] + "-" + task["node"])
    generate(task, package)
    print(verify(package))
    print(verify_rewrite(report, package))
~~~

最后一条调用仅接受仓库固定摘要的可信 GatedBlock、该目录的确切求解结果和对应生成包。它用 torch.fx 对照实际调用顺序、输入边和返回值，把选中的 n3 及其唯一使用的激活节点替换为一个调用。临时改写只影响当前 CPU 实例，不修改类、源码和模型权重。

验证对比三组不同尺度的 16×8 整块输出，FP32 绝对与相对容差均为 2e-6。还检查 7×8 输入走原路径、3 次命中和 1 次回退。退出时恢复原 forward、注销进程内算子，再验证恢复后的输出逐项相等。异常路径同样撤销替换。这是接入与数值检查，不能支撑性能、整模质量或设备部署结论。

## 复用到已运行的可信 CPU 模块

对于另一种同类门控网络，先用实际 forward 源文件、经过复核的目录和配置生成自己的 report 与 package。调用者自行提供已加载、可独占、处于 eval 模式的可信 CPU 模块，且其源码必须可读。FX 跟踪会执行模块内的 Python 逻辑，禁止把外部未知代码传入本接口。接口不导入报告指定的模型路径。

~~~python
from switch_rewrite import applied
import torch

with torch.no_grad():
    before = model(x)
with applied(model, report, package) as stats:
    actual = model(x)
    torch.testing.assert_close(actual, before, atol=2e-6, rtol=2e-6)  # FP32 示例
    assert stats["cpu"] == 1
with torch.no_grad():
    assert torch.equal(before, model(x))
~~~

程序按类名、forward 文件摘要、图摘要、选中任务和包清单核对身份，逐节点校验实际 FX 输入边、Linear 权重、投影维度与数据类型。覆盖不完整，或者即将移除的 SiLU 子模块带有改变行为的前向钩子或实例级替换时，拒绝改写。新增门控会避开原有模块名称。上下文结束自动恢复。CPU 测试还覆盖另一个 6→12→6 的实例，验证抛出异常后可以再次注册，并拒绝被改成 24 维的上投影。

## 在真实模型源码上检查形状

本地安装 Transformers 4.57.6 后可以从其源码检查 Qwen3MLP。以下只选用真实 forward 的结构，配置为教学用的 8/64 维度。不能用这份配置替代目标模型的真实 config.json，也不代表运行了完整模型。

~~~python
import importlib.util
from pathlib import Path
import sys
sys.path.insert(0, "scripts")
from switch_graph import inspect_forward

source = Path(importlib.util.find_spec("transformers").origin).parent
graph = inspect_forward(source / "models/qwen3/modeling_qwen3.py",
                        "Qwen3MLP", {"x": [16, 8]}, "float32",
                        "examples/switch_graph/tiny_config.json")
print(graph["source_sha256"], graph["nodes"])
~~~

## 匹配规则与限制

- 只处理一个指定类的无分支 forward，支持局部变量赋值、嵌套调用、无偏置 Linear、明确绑定的 SiLU、同形加法和乘法。遇到条件分支、循环、动态调用、原地操作、广播、重复定义和未知激活时停止。单图最多 64 个计算节点、128 个候选实例和 256 个实例交互。
- 模式为有序树，首项为操作名，其余为输入。以美元符号开头的变量只绑定边界值。同名变量必须指向同一条边，不同变量必须指向不同的值。内部节点不能有额外外部消费者，仅根节点可以向外输出。例如 SiLU 的输出若还被残差路径使用，两节点融合会丢失中间结果，因此禁止匹配。参数顺序不会自动交换。
- 模式只证明所声明的有序图边界和形状匹配。无法证明第三方实现数值等价，也不能发现运行时猴子补丁、权重漂移、张量实际布局或真实调用分支。示例 CPU 测试仅执行仓库内的可信样例。
- 每个模式按匹配根展开为“选项名@节点”。交互工时针对两组选项之间每一对不重叠实例计算，null 代表互斥。缺少目录项会留下 no_reviewed_match，整体无解时留下 no_verified_feasible_cover。
- `silu_mul` 生成器只接受可识别的 SiLU(gate) × up，输入必须同形且实际调用时连续。生成器和图规划共用[形状检查](../scripts/switch_codegen.py)。独立的 RMSNormGated 生成器沿用其专用边界。所有输出均禁止自动部署。

## 生成器超限后保留完整测试负载

[图规划](../scripts/switch_graph.py)按匹配位置检查新生成的 `silu_mul` 输出形状。上限是 4,194,304 个元素。超过上限的候选保留在 `matches`，并在 `excluded` 标记 `generator_capacity`，不会进入工时、互斥或精确覆盖计算。同一个目录项在另一处仍可参与选取。同形的已有实现使用自身的适用条件。

有可行覆盖时，按选中路径重建依赖。无替代路径时保留受阻位置，`plan` 为空。只有别处缺少实现时，该位置的容量排除不算未解缺口。联合调优遇到超限热点，只有来源文件、行号、形状、类型和关键路径贡献相符，且覆盖无缺口、未指定补丁绑定时，才返回 `review_existing_cover` 给性能优化 Skill 复核。该建议不生成包，不允许部署。

运行下列 CPU 测试可复核边界和[原始数据集](../benchmarks/query_rewrite/README.md)排批。

~~~sh
python -B -X utf8 tests/switch_extras/switch_graph_capacity_cases.py -v
~~~

仓内 GatedBlock 示例将输入末维 8 投影到 64。固定 Batch 16、长度 4096 时，融合方案的目录估价为 4.25 小时。长度增加到 4097 时，旧版仍选该方案却无法生成。修正后，复用激活和乘法，估价为 5 小时。这里的费用只来自示例目录。

按 357 条原始请求的 UTF-8 字节长度做容量压力测试。每字节假设一个位置，分别将每组长度相加或按组内最长请求补齐，再乘示例投影宽度 64。每种布局都核对四档合计 497 个组，取每档主测和补测中最接近上限的两侧可用形状调用实际求解器。表内每格分别列主测与补测的组数。

| 固定 Batch | 总组数 | 长度相加时超限 | 补齐时超限 |
|---:|---:|---:|---:|
| 1 | 320 / 37 | 0 / 0 | 0 / 0 |
| 5 | 64 / 8 | 1 / 0 | 6 / 1 |
| 8 | 40 / 5 | 33 / 4 | 40 / 4 |
| 16 | 20 / 3 | 20 / 3 | 20 / 3 |

这是字节长度与示例算子组合的反例。不能推断生产 token 数、真实调度、算子适配率或服务性能。正式验收仍需逐个模型验证分词与权重，核对实际形状、TP 分片和分块预填充。不得截断请求、删去尾批或改用在线并发来满足生成器限制。
