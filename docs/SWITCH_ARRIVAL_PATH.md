# 后到请求的首字依赖回放

[首字筛选](SWITCH_ARRIVAL_TAIL.md) · [源码调用与算子筛选](SWITCH_ARRIVAL_SITES.md) · [联合寻优](SWITCH_JOINT_CHECKS.md) · [验收状态](SWITCH_READINESS.md)

当候选的首字延迟 P95 超限，先确认哪个请求慢了，再用独立的同步轨迹检查可能原因。适用于有计划到达时刻和逐步调度记录的离线回放。原始计时、插桩、CSV 和请求内容留在本地。固定 Batch 的 [query_rewrite](../benchmarks/query_rewrite/README.md) 仍须独立执行。

## 先排除两个误判

1. 对照和候选按各自的延迟排序，两个 P95 可能落在不同请求上。先保留原分位数门槛，再确定候选 P95 对应的正式轮次与全局提交序号。用同一轮、同一序号的对照拆分派发前后耗时。相同首字延迟下沿用分位数的等待和调度窗口排序，完全相同取最早轮次和序号。输出并列个数，不能从一个代表样本推断所有请求都如此。
2. 保存激活后，绑定请求计划、工作负载、协议、配对轮次、对照或候选、请求和所有 rank 时钟。原样交换第 0 和第 2 对，也会被 [采集与核验](../scripts/switch_joint_evidence.py) 拒绝。旧版无调度轨迹且整组缺少顺序摘要的数据仅按原协议回放，不能独立证明轮次，也不能进入本次依赖回放。带调度轨迹的旧回执缺少新绑定时须重新采集，禁止事后改写。

合成反例中，两臂的客户侧等待逐条完全相同。旧算法分别选中不同的 P95 请求，报告派发前增加 0.12 ms、派发后减少 0.02 ms。正确配对给出派发前变化 0、派发后增加 0.11 ms，保留原首字门槛失败。另一个反例中，原实现允许将 2.95 ms 的慢样本整轮移入预热，使首字余量从 −0.475 变为 0。现在回放直接拒绝此次换位。

## 从两次独立采集到一份诊断

两份回执的时钟独立，实际调度必须一致。逐臂核对每次激活的物理 rank、DP 副本、PP 阶段、TP 通道和各步请求组成，包含分块、草稿宽度和输出。仅总输入输出相同不足以通过。若存在源码调用证据，[门控变化与替代瓶颈](SWITCH_ARRIVAL_SITES.md)还可以复核总时长持平时的优化方向。该提示与本页的延迟退化判定分别保留。

使用 `case["arrival_steps"] = "switch-arrival-steps/v1"` 和 `policy["scope"] = "offline"` 重新生成计划。两次调用 [collect](../scripts/switch_joint_evidence.py) 共享同一筛选请求和此前已核验的计时历史，但每次采集各自激活、释放并留证。

- 普通调用返回 `screen`。提供标准请求、单调时钟、激活和 [rank 调度记录](SWITCH_ARRIVAL_TAIL.md)。禁止附带 `arrival_path`。
- 独立调用传入 `arrival_profile_root`，激活持有方在释放时提供 `proof["arrival_path"]`，返回协议为 `switch-arrival-profile/v1` 的 `instrumented`。检查全部预热和正式样本。插桩协议不能用于普通筛选、部署准入或服务经验训练。诊断不授予额外卡时，回执重放不会发起新实验。
- [回放入口](../scripts/switch_arrival_path.py) 先用原筛选历史重建决策，拒绝更换候选。两次采集必须具有不相交的样本和 rank 证明。逐请求核验相同输入、到达计划、输出、有效长度、缓存命中与结束方式。仅选择计时阶段锁定的那个请求序号，抽取它在独立插桩所有正式轮次、所有对照和候选中的首字路径。不会在插桩后重新挑一个最慢序号。

调用方将 `case`、`policy`、`profile`、`request`、`screen`、`instrumented` 保存到同一份私有 JSON，后续选点可附上此前计时回执数组 `history` 和原审核截止日 `before`。要求原始筛选计划可在当前经验库中独立重放。单独的汇总表或推荐结果不足以回放。

~~~powershell
python -B -X utf8 scripts/switch_loop.py joint arrival-path private/bundle.json --exports private/msprof
~~~

### 每个激活的输入契约

| 字段 | 核验规则 |
| --- | --- |
| schema、synthetic、sample_id | 分别为 `switch-arrival-path/v1`、同一来源布尔标识和本次激活身份 |
| files | 使用[已有导出契约](../scripts/switch_rewrite_export.py)的相对路径、SHA-256、设备和 rank 映射。每次激活使用独立文件。CSV 每行 Capture ID 等于本次 sample_id。采集方须保留原始关联依据，缺失时放弃 |
| clocks | 每个物理 rank 一个 [时钟模型](../scripts/switch_rewrite_clock.py)，锚点含空闲 rank，必须覆盖整个激活。所有设备事件连同端点误差须唯一落入该 rank 的一个步骤 |
| host | 每项包含 id、kind、thread、start_ns、end_ns、deps 和 slots。以激活起点为零，单位 ns。slots 为严格递增的全局提交序号。主机类别沿用 queue、launch、schedule、compile、sync。服务端排队须有下发前的实际事件 |
| device_deps | 按 `d{rank}_{index}` 关联父事件。index 是同一 rank 的 CSV 任务按开始时间排序后的零基序号。每个设备任务都要能回溯到该请求的 CPU 下发 |
| first、finishes | 分别按全局提交序号给出首字和请求结束所依赖的事件 ID 列表。要求每个参与 rank 的每个预填充任务都通向对应首字，每个任务都通向对应结束。自己的 Decode 不得作为首字先决条件 |

[请求级依赖图](../scripts/switch_arrival_graph.py)只沿有明确依赖且保留同一请求身份的边回溯。时间重叠、邻近和同一 TP 组都不足以建立依赖。时钟误差可能改变先后顺序时拒绝该边。共享步骤可服务多个请求，单个请求的关键路径不累加并行 rank 时长。候选的延迟归因只使用实际下发到首字可见之间的事件，客户侧等待另列。

### 如何阅读结果

[关键路径上下界](../scripts/switch_chain_bounds.py)保留等长和时钟误差范围内的替代路径，空档留作未解释时间。报告按正式轮次合并同一序号，分别给出上下界、调用计数、保守占比和路径变化。调用计数为设备任务片段数，精确算子调用、输入形状和源码还需单独的调用点证据。报告不能触发自动生成算子。

仅当原始配对样本派发后变慢、所有插桩正式轮次都复现、主要类别一致且明确、每轮关键路径增长超过误差、该类别最小增长仍超过对照未解释时间时，才列出建议复核的配置。若仅改变路径构成而新增延迟全部落在空档内，保留复查时钟与重采集的建议。任何结果都不证明提速或因果。

## 离线复现

~~~powershell
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_arrival*.py' -v
~~~

[合成采集示例](../tests/switch_extras/switch_arrival_path_fixtures.py)和[正反对照](../tests/switch_extras/switch_arrival_path_cases.py)仅在本地临时目录生成 CSV。覆盖跨轮换位、错配、时钟漂移、空闲 rank、误用其他请求、缺任务、重复激活、诊断混入普通计时和不同瓶颈。历史 APC 分组均值仍为 `needs_request_clocks`，没有补填事件或设备性能。

在仓库根目录可用下列 PowerShell 命令重算[验收记录](SWITCH_READINESS.md)中的六组摘要。每次激活身份随机生成，摘要只纳入配对代表样本、两臂路径结果和诊断建议。未复现与仅空档增长两组都不能给出调参建议。

~~~powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:TORCH_DEVICE_BACKEND_AUTOLOAD = "0"
@'
import sys
sys.path[:0] = ['scripts','tests/switch_extras']
from switch_arrival_path_cases import audit, build,repeat
from switch_trial import digest,script_id
import tempfile,unittest
from pathlib import Path
import json
test=unittest.TestCase()
try:
 for kind in ['no_repeat','slack','comm','launch','queue','dma']:
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        job=build(test,root,'comm' if kind in ('no_repeat','slack') else 'compute')
        if kind!='no_repeat':
            repeat(job,root,kind)
        out=audit.replay(job,root)
        print(kind,out['change']['after'],out['change']['action'],out['change']['review_axes'],digest([out['witness'],out['change'],out['arms']]))
        print('arm totals',out['arms']['treatment']['critical_ns'],out['arms']['treatment']['span_ns'],out['arms']['treatment']['unattributed_ns'])
        assert all(script_id('switch_'+k+'.py')==v for k,v in out['scripts'].items())
        assert not out['service_training'] and not out['deployment_permitted'] and not out['timing_screen_pass']
        assert out['synthetic'] and out['diagnostic_only'] and not out['performance_evidence'] and not out['quality_evidence']
finally: test.doCleanups()
'@ | python -B -X utf8 -
~~~
