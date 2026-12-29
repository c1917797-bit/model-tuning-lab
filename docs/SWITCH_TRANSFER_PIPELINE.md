# 混合注意力模型的流水线并行迁移复核

换模时，只要对照或候选有一臂采用流水线并行（PP 大于 1），且模型同时包含全注意力和线性注意力层，就要核对完整层序及各阶段分布。单阶段或非混合模型保留原协议。

## 为什么只看总层数会误判

以 [switch_joint.json](../configs/switch_joint.json) 为例，从 TP4、PP1 改为 TP2、PP2。两种模型都有 64 层，其中 16 层全注意力（F）、48 层线性注意力（L）。按连续等深分段，每阶段 32 层。

| 层序 | 第一阶段 | 第二阶段 | 最重阶段单卡缓存估算 |
|---|---|---|---|
| LLLF 重复 16 次 | 8F + 24L | 8F + 24L | 6.2197265625 GiB |
| 先 16F 后 48L | 16F + 16L | 32L | 10.746484375 GiB |

修复前，两种布局在旧特征中距离相同。合成源收益为 0.5、噪声为 0.1、成本为 0.01 时，两者的校准净下界均为 `0.12652304504236478`。修复后，第二种布局不能借第一种的正收益加分。上述数值来自合成输入，不能当作实测收益或设备显存峰值。

## 本地复现

在仓库根目录运行以下 Python 代码。前两行输出取自[缓存估算器](SWITCH_HYBRID_BUDGET.md)。最后一行直接复算旧特征的数学结果，绕过了新迁移准入判断。

~~~python
import json
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
import switch_space
from switch_planner import transfer

case = json.loads(Path("configs/switch_joint.json").read_text(encoding="utf-8"))
cfg = dict(case["baseline"], tp=2, pp=2)
L, F = "linear_attention", "full_attention"
for order in ([L, L, L, F] * 16, [F] * 16 + [L] * 48):
    case["model"]["layer_types"] = order
    print(switch_space.estimate(case, cfg)["kv_required_gib"])
print(transfer([([1, 0.15] + [0] * 27, 0.5)], [1] + [0] * 28, [], 0.1, 0.01)["net_lower"])
~~~

运行 [10 项专项测试](../tests/switch_extras/switch_transfer_pipeline_cases.py)，在临时台账中核对实际选点与按日期留出的预测是否一致。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_transfer_pipeline_cases.py' -v
~~~

## 如何判断

已知 `model.layer_types` 时，协议将完整层序和两臂各阶段的 `full_layers`、`linear_layers` 写入 `pipeline`，并绑定工作负载签名。复核会重算分段，拒绝无效层序、不能均分的层数和被改写的阶段统计。

- `pipeline_unknown` 表示任一侧缺少布局证据。旧记录仍能回放，不能据此借用正收益，也不能用后来提供的层序追认旧实验。
- `pipeline_mismatch` 表示布局不同。即使各阶段统计相同，层序不同也不加分。查看留出报告的 `pipeline_exclusions` 定位来源。布局相同仍需通过[其他迁移条件](SWITCH_JOINT_TRANSFER.md)。
- `negative_veto` 表示存在仍适用的否决。缺少层序不会解除原本适用的质量否决。目标实现不变时，重新审核或为相同配置补录层序也不能抹去既有失败。检查 `blocked_by` 和 `target_vetoes`。

连续等深分段是预算假设。实际引擎的层到 Rank 映射、非均匀切分、缓存分配和运行峰值须另行核验，不能从配置推定。上述复核只用本地 CPU，不发起设备实验。
