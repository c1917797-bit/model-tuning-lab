# 单步门控 Delta 状态更新

这项检查把模型计算中的一个状态更新拆成可验证单元。生成目标为 Triton Ascend 源码。CPU 端实际编译并运行 [switch_cpu.py](../scripts/switch_cpu.py) 的 `step` 与 `addcmul_step`，使用独立 FP64 参考逐步核对。没有加载模型权重、导入 NPU 后端或编译目标二进制。

## 运行和文件

在仓库根目录使用可运行 CPU PyTorch、NumPy 的 Python 解释器。输出目录必须尚不存在，建议放在仓库外。默认 Batch 16、宽度 8，二者的支持范围均为 1 到 64 的整数。

```sh
python -B scripts/switch_delta.py --out NEW_DIR --batch 16 --width 8
python -B tests/switch_extras/switch_delta_cases.py -v
```

调用 `switch_delta.generate_verify(out, batch=16, width=8)` 返回与 `manifest.json` 相同的报告，包括检查次数、误差、随机种子、PyTorch 与 NumPy 版本，以及 CPU 代码、验证脚本和 `delta_kernel.py` 的 SHA-256。若中途失败，保留目录用于排查。缺少完整清单的源码不能作为成功结果复用。

## 计算边界

输入均为连续 FP32，单头、逐样本、无梯度。状态 S 为 [B,D,D]，查询 q、键 k、值 v 为 [B,D]，衰减 d 为 [B,1,1]，更新权重 β 为 [B,1]。归一化的键和两个门控值由调用方提供。令每个向量都是列向量，逐样本执行四步。

1. 旧状态衰减为 A = d S。
2. 残差 r = β (v − Aᵀ k)。
3. 新状态 S′ = A + k rᵀ。
4. 从新状态读取 y = S′ᵀ q。

每一步返回独立的新状态和输出，原始状态保持不变。生成的内核为每个样本分配一个程序，沿状态第一维归约，两个矩阵维度都用掩码保护非整块尾部。宽度 9 例如使用 16 × 16 的逻辑块。当前范围没有多头重排、卷积、变长序列、分块预填充、并行扫描、缓存管理或反向传播，不对应完整 MegaGDN。

输入要求稠密连续、无惰性负号，且状态、向量与门控值都必须有限。单纯的连续性检查无法发现指针读取忽略逻辑负号的问题。设备入口在调用前后还会检查非有限值，这可能增加设备同步次数，不能将含检查的计时当成裸内核耗时。

## 验证及反例

CPU 编译使用 `torch.jit.script`。独立参考使用 NumPy FP64 的 `einsum`，不复用 PyTorch 矩阵乘法和更新函数。两个候选和 FP64 参考都沿各自的历史状态递推。固定种子 3129，分别从零和非零状态运行 12 步，覆盖不更新、完全遗忘、零键和连续随机门控。每步检查整个状态矩阵和全部输出向量，要求有限，逐元素绝对误差上限为 `2e-6 + 1e-5 × |参考值|`。

验证器故意破坏状态和输出，确认能发现差异。单元测试还覆盖旧状态读出错误、错误形状、非连续布局、错误精度、非有限值以及非法宽度。CPU 通过只说明两个本地实现符合样例的数值契约。报告始终保留 `device_compiled=false` 和 `deployment_permitted=false`。上卡前仍须按[算子验证流程](../.agents/skills/ascend-operator-optimization/SKILL.md)冻结工具链、设备和输入，验证目标编译、逐步状态、运行时调用、资源占用和回退。
