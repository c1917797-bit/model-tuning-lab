# 从计算图缺口生成 SiLU 乘法算子

本页介绍经过审阅的模式 `silu(gate) * up`。输入为同形、连续、同设备、不需要梯度的两个浮点张量。另一种模式见[门控 RMSNorm 的 CPU 生成和交付](SWITCH_GATED_NORM.md)。两者均不生成 GDN 递推、门控状态、缓存更新或 MegaGDN，也不会改动已安装的框架。

## 在 CPU 上从图生成和检验

以下命令使用仓库中的批量 16 示例。需要 NumPy、SciPy 和带可撤销 `torch.library.Library` 的 CPU PyTorch。输出目录须为新目录。示例使用操作系统临时目录，结束后自动清理。每次运行从仓库根目录开始。

```sh
python -B tests/switch_extras/switch_codegen_cases.py -v
```

也可以在仓库根目录执行以下 Python 代码。

```python
import sys
import tempfile
from pathlib import Path
import torch

sys.path.insert(0, "scripts")
from switch_graph import analyze
from switch_codegen import generate, registered, verify

sample = Path("examples/switch_graph")
graph = analyze(sample / "modeling.py", sample / "catalog.json")
task, = graph["generation_tasks"]
assert task["shape"] == [16, 64]
with tempfile.TemporaryDirectory() as work:
    package = Path(work) / "gate"
    manifest = generate(task, package)
    print(verify(package))
    x = torch.linspace(-3, 3, 16*64, device="cpu").view(16, 64)
    up = torch.ones_like(x)
    baseline = torch.nn.functional.silu(x) * up
    with registered(package, enabled=True) as gate:
        actual = gate(x, up)
        torch.testing.assert_close(actual, baseline, atol=2e-6, rtol=2e-6)
        assert gate.stats["cpu"] == 1
    assert torch.equal(gate(x, up), baseline)
```

需要保留文件时，把 `graph["generation_tasks"][0]` 单独保存为 UTF-8 的 TASK.json，在仓库外新建输出包。

```sh
python -B scripts/switch_codegen.py generate TASK.json --out NEW_DIR
python -B scripts/switch_codegen.py verify NEW_DIR
```

输入任务只允许 `kind`、`node`、`shape`、`dtype`、`graph_sha256` 五个字段。节点名为 n 加数字，维数为 1 到 5，元素总数不超过 4,194,304。来源图的摘要必须由上游对照审阅后的模型与目录复核。孤立的任务摘要无法证明图来源和执行路径。生成器检查所有字段，用固定模板生成源码，并对每个 Python 文件做语法编译。导入前根据任务重新生成全部字节并逐文件比较，仅从内部临时目录加载重新生成的受控源码。输入任务不包含目录、可执行表达式、模型源码或插件地址。

| 生成物 | 用途 |
| --- | --- |
| `manifest.json` | 任务标识、按任务区分的命名空间、全部载荷哈希、未完成的验证 |
| `cases.json` | 实际形状、整块、尾块、单元素用例，按形状去重。无时间、分数或虚构基线 |
| `adapter.py` | CPU TorchScript 和 PyTorch CPU、PrivateUse1 调度器，默认关闭 |
| `check_cpu.py` | 隔离进程里的 CPU 数值检验、故意破坏输出、禁用、卸载与重新注册 |
| `kernel.py` | Triton Ascend 内核，每个程序处理一个块，尾部加载和存储均有掩码 |
| `standalone.py` | 由获准运行器调用的独立设备评估器，不提供自动上卡入口 |

计算采用 FP32 中间值，输出转换为输入类型。独立参考使用 FP64 的 `torch.nn.functional.silu` 乘上 FP64 的第二个输入，最后转换一次。绝对和相对容差分别对 FP32 取 0.000002、FP16 取 0.002、BF16 取 0.016。形状或类型变化、非有限值、超差均不能通过。低精度原生组合可能在乘法前发生一次舍入，因此不要把这个局部容差结论扩展为模型精度等价。

框架调用点使用 `with registered(package, enabled=True) as gate`，在已经确认的原始 SiLU 乘法位置调用 `gate(gate_tensor, up_tensor)`。禁用、形状或布局不匹配、梯度路径使用原生实现。显式启用的后端编译或执行错误直接抛出，避免误报候选已生效。上下文正常结束或异常退出都会撤销注册，已交出的 handle 恢复原生路径。不要保存内部 op 引用，也不要在执行并发请求时切换注册。计数器仅证明本进程的分派路径。此包只供局部验证，正式交付另需遵守[可撤销交付规范](../.agents/skills/runtime-monkeypatch-delivery/SKILL.md)并核查每个 worker 的启用、禁用、卸载、重启及设备释放。

## 输入范围与测量边界

注册路径只接受选中形状。独立内核还接受该包 `cases.json` 中的边界形状。两个输入必须是稠密连续的 strided 张量，且不能带惰性负号。即使负视图连续，其存储仍可能是正值，直接读取指针就会算错。有惰性负号时注册路径回退到原生算子。

FP32 中 `sigmoid(-90)` 可能舍入到零，若随后乘上 1e38，FP64 参考结果约为 −7.37。为避免这种误差及低精度输出溢出，候选路径要求 gate 绝对值不超过 80，up 绝对值在 FP16 下不超过 500，在 BF16 和 FP32 下不超过 1e30。超过边界或含 NaN、Inf 时抛出异常。CPU 脚本和目标入口采用相同边界。检查会引入额外计算和设备等待，独立计时包含这些开销，仅能解释整个被测调用。

## 与 CannBot 的独立算子工作流连接

遵循仓库的 [CannBot 工作流](../.agents/skills/ascend-operator-optimization/references/cannbot-workflow.md)。把 `cases.json` 和源码摘要交给独立工作区的 standalone 适配器，冻结生成包及设备基线。计划中的形状源自同一图任务，边界用例仅用于检验掩码。生成包不代替官方 campaign。当前不自动安装插件、不调用模型提供方、不修改运行中任务。

经独立准入的运行器需先验证设备归属、专用工具链、PyTorch、torch_npu、Triton Ascend 及源码身份。在受信任的隔离副本中使用禁用字节码缓存的 Python，按约定交错调用 `standalone.evaluate(arm="control" 或 "candidate", current_device=已核实逻辑卡号, repetitions=次数, warmups=预热数)`。此调用确实会上卡。control 使用原生算子，candidate 首次调用触发 Triton 目标编译。输入以相同种子逐次变更，数据搬运与参考校验在计时区间之外，每次前后显式同步。返回每个 case 的 `passed`、同步耗时样本、`elapsed_us` 中位数和最大绝对误差。输出错误或运行失败立即停止，运行器保留失败记录，不能把失败计作加速。独立算子结果仍需对照被加载二进制、实际调度及复测记录验证。

取得真实封存的 campaign 后，以实际插件版本调用仓库原有 `check_score_inputs.py`，前置检查会拒绝不同算子或不同用例集。

```sh
python -B scripts/switch_codegen.py score-inputs NEW_DIR --campaign CAMPAIGN.json --scoring-revision 3ed2864
python -B scripts/switch_codegen.py score-inputs NEW_DIR --campaign CAMPAIGN.json --scoring-revision 3ed2864 --report REPORT.json
```

版本选项只支持已登记的 `3ed2864` 和 `ba2de6e`，必须按实际评分代码选择。缺少 `baseline_us`、`target_us` 等字段时拒绝检查。省略报告只能检查评分定义域，不能确认计时和实际得分。此入口不验证 campaign 真实性、官方工作流是否成功或是否满足上线要求。CPU 验证不会导入目标运行时或声称完成设备编译。
