# 逐 Rank 导入固定批的 msprof 原始事件

[导入器](../scripts/switch_rewrite_export.py)只读调用方明确声明的本地 CSV。一次调用对应同一激活期间的完整导出，可包含多个请求组。输出保留各 Rank 自己的原始时钟。后续用[独立的时钟校验](../scripts/switch_rewrite_clock.py)与[执行步骤](SWITCH_REWRITE_EXECUTION.md)逐组关联，再归因热点。

## 声明输入

```python
from pathlib import Path
from switch_rewrite_export import load

files = [
    {
        "path": "worker/kernel_details.csv",
        "sha256": reviewed_file_sha256,
        "devices": [
            {"device": 7, "rank": 0, "idle": False},
            {"device": 2, "rank": 1, "idle": False},
            {"device": 5, "rank": 2, "idle": True},
        ],
    }
]
events = load(Path(local_export_root), files)
```

使用受信的本地目录和独立记录的文件原始字节 SHA-256。换行和 UTF-8 BOM 也计入摘要。文件名须以 `task_time`、`kernel_details` 或 `op_summary` 开头，扩展名为 `.csv`。相对路径用正斜杠分隔。拒绝绝对路径、网络路径、目录跳转、保留名、链接、重解析点和非常规文件。读取前后核对文件身份，解析期间对实际读取的字节计算摘要。导入期间不要替换文件或修改目录。

- 单份导出可以声明多个独立设备。多份导出时每份只对应一个物理 Rank，各文件允许使用相同的本地设备序号。目录名形如 `msprof-rank0` 时必须与声明一致。
- 每个物理 Rank 只出现一次，编号从 0 连续。未声明的设备、缺失的活动 Rank、复用活动文件、混合不同导出族或显式不同的 Run ID / Capture ID 都会失败。外层还须核对实际参与的 Rank 总数、设备映射和激活身份。
- `idle=true` 仅当该 Rank 在本次激活的所有组中均无设备任务时使用。独立空闲文件可仅保留表头。空闲 Rank 若存在设备事件，或者所有 Rank 都无活动，导入会失败。
- 显式 `Synthetic` 等布尔列接受 0、1、false、true。标为合成的记录会保留 `synthetic=true`。混合标记、未知布尔值及作用域冲突会失败。没有合成标识时该字段为假，仍需独立核查来源。

## 时钟和事件

沿用 [switch_profile](../scripts/switch_profile.py) 的 msprof20 字段解析、分类和操作数规则。支持明确的设备号、任务类型和名称，名称可用 OP Type。起点需要单位，终点可来自持续时间或结束时间。支持 ns、us、µs、μs、ms、s，也识别 `Task End(us)`、`Task Stop Time(ms)` 等结束列。时间须能精确换算为非负整数纳秒，且小于 2⁶³。持续时间与结束时间同时提供时必须吻合。重复列、单位不明确、缺时钟、非正区间或不足一纳秒的尾数都会失败。明确标为主机 API 或标记的行依照原分类器跳过。

| 结果 | 用途 |
|---|---|
| `timelines[rank][i]` | 依开始时间排序的半开区间 `(start_ns, end_ns, family, label)`，保留并行和重叠任务 |
| `metadata[rank][i]` | 同一事件的 `canonical_label`、`shape`、`dtype`。索引随事件一起排序 |
| `files_sha256` | 声明列表的规范 JSON 摘要，绑定路径、文件摘要、映射与空闲状态 |
| `idle_ranks` | 明确空闲的物理 Rank。对应的两张事件表均为空 |
| `synthetic` | 已识别的合成来源标志 |

任务名仅保留公开类别或不透明散列别名。只有明确的 SiLU 乘法及门控 RMSNorm 操作可提供候选形状。相乘的两路输入必须同形同类型，门控 RMSNorm 还需要一维缩放输入与隐藏宽度和类型相符。缺件、类型冲突或名称歧义时形状和类型留空。原始图路径、源码路径、主机名、运行编号和操作数文本不进入返回结果。

原始时钟仍应保存在私有环境。仅靠 CSV 无法证明各文件确实来自同一次执行，不能据此推断服务时延、并行收益或源码位置。需再核对激活证明、时间锚点和受审源码。

## 本地回归

```sh
python -B -X utf8 tests/switch_extras/switch_rewrite_export_cases.py
```

测试使用合成 CSV 和仓内已有四卡合成样例，核对与原分类器的一致性、纳秒精度、设备重映射、空闲 Rank、文件变化、混合来源和脱敏。硬链接反例使用模拟文件属性，避免依赖本机创建链接的权限。
