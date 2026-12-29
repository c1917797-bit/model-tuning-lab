# 固定批换模的卡时估算

[估算器](../scripts/switch_rewrite_cost.py)用[预检计划](SWITCH_REWRITE_PREFLIGHT.md)中的逐行输入长度和外部声明的速率，分别计算首轮主测、首轮补测、换代主测与换代补测。所有时间结果以卡纳秒为单位。表中没有准入额度，也不会预订设备、启动引擎或产生实付账单。

## 生成价格表

先用 `switch_query_rewrite.check(plan)` 核对原始语料和已冻结的预检计划。估算器复核计划、三臂生效配置和输入长度的绑定，不重复读取原始文件。它拒绝缺分词结果、缺档、配置漂移及容量不可行的计划。只完成容量预检也能估价，权重、布局和实际执行资格仍需独立核查。

下例的 `rates` 由使用方提供，键为臂名和整数批宽。每档独立填写六个整数。需要使用与整臂实际配置和输入分布相符的保守费率，保留其测量条件和来源。

```python
import switch_query_rewrite
from switch_rewrite_cost import estimate
from switch_trial import digest

switch_query_rewrite.check(plan)
price = {
    "schema": "switch-rewrite-price/v1",
    "plan_sha256": digest(plan),
    "arms": {
        name: {
            "arm_sha256": digest(spec),
            "settings_sha256": plan["preflight"]["settings_sha256"][name],
            "batches": [
                {"batch": width, **rates[name][width]} for width in (1, 5, 8, 16)
            ],
        }
        for name, spec in plan["arms"].items()
    },
}
report = estimate(plan, price)
```

| 每档费率字段 | 输入口径 |
|---|---|
| `prefill_tps` | 全部已分配卡共同处理的输入 token/s，正整数 |
| `decode_tps` | 整臂完整输出路径的 token/s，正整数，保留完整生成上限 |
| `draft_tps` | 整臂每秒额外处理的草稿位置数，含草稿与校验成本。MTP 启用时必须为正，关闭时可填 0 |
| `startup_ns`、`release_ns` | 每次激活启动和退出回收的墙钟纳秒，各自非负 |
| `group_ns` | 每次整批提交的固定墙钟开销，非负 |

费率和开销的上限是 2⁶³ − 1。布尔值、小数和额外字段均无效。若多个臂的生效设置恰好相同，仍要分别绑定各自的制品和运行时身份。修改最大输出、批次或价格后，保留原始记录并重算。

## 从一组请求算到两阶段

设某批宽为 B，最大生成为 M，每请求草稿步数为 D。对每一组单独计算下列三项，每项的墙钟纳秒都使用整数公式 ⌈token 数 × 10⁹ ÷ 对应速率⌉，再计入 `group_ns`。零个草稿位置按 0 处理。

1. 输入按当前臂分词器的每行实际 token 数求和。重复文本和补位均按实际执行次数计入。
2. 输出按 B × M 预留。即使可能提前遇到 EOS，也不给预先折扣。
3. 额外草稿按 B × (M − 1) × D 预留。首个 token 由预填充产生，其余每个位置都可能按完整宽度提出草稿并验证。终轮也不减少宽度。草稿预算追加在完整输出路径之上。

每次激活覆盖同一阶段、分区、档位、轮次下单个臂的全部组。组成本求和后加一次启动和一次回收，再乘该臂的卡数。用 TP × DP × PP 核对实际配置，不因 DP、前缀缓存或预计接受率减少用量。每轮两臂依次执行，第一轮先对照，下一轮反转，预热与实测连续交替。进入新的分区或档位时重新从对照开始。首轮由 `new_native` 对照 `new_optimized`，换代由 `old_best` 对照新一轮 `new_optimized`。

## 核账与限制

- `stage_ns.front.batches` 和 `stage_ns.front.coverage` 分列首轮主测和补测。换代的对应两项在 `stage_ns.comparison`。四项相加得到 `total_ns`。`warmup_ns` 与 `measured_ns` 按同一结构分列预热和计划实测轮的估算。未进入第二阶段时，不得把预留的换代成本视作实际花费。
- `batches[i].stages.front.batches` 等记录包含 `rounds` 和 `per_activation`。每臂的 `group_input_tokens` 与 `group_card_ns` 依照原始组序排列。后者已经计入卡数和每组开销，另加启动和回收卡纳秒形成单次激活合计。`counts` 汇总全部计划执行次数。
- 金额比较应直接使用整数卡纳秒，避免先转浮点秒。全部结果都标记 `timing_measured=false`、`service_evidence=false`、`deployment_permitted=false`。估算取决于声明速率，实际运行还可能有意外编译、排队、重试、额外采样和故障回收。另行记录真实占卡区间并复核。

## 合成反例

按默认一轮预热、三轮实测、两阶段各两臂，全计划有 128 次激活和 7,952 组，共 23,120 个请求槽，其中补位 272 个。为方便手算，设每行输入 100、输出上限 16，令两项速率均为每秒 10⁹ 个 token，每臂 4 卡，每次启动 1,000 ns、回收 100 ns，每组开销 50 ns，无草稿。

若把每档简化为一次激活、357 行，直接套用两次 [通用流量估算](../scripts/switch_traffic.py)，结果为 10,883,072 卡纳秒。逐组重算得到 12,881,280 卡纳秒。差额由补位 126,208、补测额外激活与回收 281,600、每组开销 1,590,400 卡纳秒组成。示例数字仅用于检查算术，不能用于真实费率或性能判断。

```sh
python -B -X utf8 tests/switch_extras/switch_rewrite_cost_cases.py
```
