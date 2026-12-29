# 在实际 Python 下发路径核对门控算子

[SiteRecorder](../scripts/switch_rewrite_site_capture.py) 仅用于独立的 [msprof 诊断](SWITCH_REWRITE_MSPROF.md)。它默认关闭，只接受调用方已加载、受信任的 Python 函数或绑定方法。它不加载回执指定的模块，不反序列化模型，不执行所读源码。采集器不启动设备或服务，不提供部署许可。

## 先在 CPU 上验证真实调用

在仓库中将 `scripts` 加入导入路径。以下示例使用本地已安装的 PyTorch 和仓内受信任的 CPU 函数，输入由程序构造。

~~~python
import torch
from switch_cpu import baseline_gate
from switch_rewrite_host_capture import Recorder
from switch_rewrite_site_capture import SiteRecorder

rec = Recorder(group_index=0, slots=1)
sites = SiteRecorder(rec, enabled=True)
sites.prepare(baseline_gate)
gate = torch.arange(24, device="cpu", dtype=torch.float32).view(3, 8)
up = torch.ones_like(gate)
with torch.inference_mode(), rec.span("launch") as launch:
    with sites.observe(launch, baseline_gate):
        value = baseline_gate(gate, up)

rec.finish(0, deps=[launch])
host = rec.export({})
local_calls = sites.observations()
assert local_calls[0]["shape"] == [3, 8]
~~~

`observations()` 只给出实际 Python 调用的标签、源码行、文件摘要、形状、类型和调用时刻。此例没有设备事件，调用 `sites.export(host)` 会被拒绝。CPU 测试不能证明发生设备融合、替换成功或获得收益。

## 观测边界

1. 每组使用一个 [Recorder](SWITCH_REWRITE_HOST_CAPTURE.md) 和一个 `SiteRecorder`。通过 `enabled=True` 显式开启。建议在进入下发区间前调用 `sites.prepare(fn, expected_sha256=pin)`，其中 `pin` 取自独立复核并冻结的模型源码。保留加载制品的版本证据。运行时文件摘要不能替代对已加载制品的审核。
2. 只在同线程正在执行的 `launch` 区间内使用 `with sites.observe(launch, fn)` 包住原来的实际调用。绑定方法传 `model.forward`，模型仍按原来的 `model(x)` 调用。每个下发区间仅容纳一次可核验的门控调用。若运行时没有这种观察边界，保留缺口，不拆分或额外执行原模型来构造证明。
3. 观测模式通过当前线程的 `TorchDispatchMode` 拦截即时执行的 `aten.silu.default` 和 `aten.mul.Tensor`。前者必须来自 `torch.nn.functional.silu`，后者的左操作数必须是前者返回的同一个对象。检查真实调用帧、源码行和绑定实例。读取实际输入及结果的形状、浮点类型与设备一致性，拒绝广播、类型转换、元张量、歧义调用和嵌套分派模式。只支持普通稠密张量的 FP16、BF16 和 FP32 路径。
4. `observed_ns` 取自首次 SiLU 分派前的 `time.perf_counter_ns()`，必须位于对应的左闭右开下发窗口。异常会退出局部模式，失败的观察不能导出。不会替换模型方法、安装进程级跟踪器或保留张量值。观察本身会增加运行开销，不能混入正式性能回执。
5. 输出时重新读取函数所属的 UTF-8 文件，将 CRLF 归一为 LF 后计算 SHA-256。用[现有源码行检查](../scripts/switch_graph.py)核对该行是否唯一对应受支持的 `F.silu(gate) * up`。动态执行和静态源码必须同时成立。不同源码版本、注释行、无法定位的编译图、跨行表达式或不同的融合自定义算子路径不能据此获得调用点证明。

## 有独立设备证据时再关联

沿用原有下发与同步顺序。以下片段中的关联号、原始事件与直接依赖关系均由已授权的实际运行时提供。它假设调用方已观察到该下发确实直接驱动这些设备片段，并已获得完备的每槽完成依赖。

~~~python
segments = [rec.device(key, deps=[launch]) for key in runtime_correlations]
sites.link(launch, segments)
# Register every actual slot finish on its original completion path.
host = rec.export(verified_mapping)
calls = sites.export(host)
~~~

`verified_mapping` 按运行时关联号显式指定物理 Rank 与该 Rank 在整次激活排序时间线内的零基索引。遵循[设备映射规则](SWITCH_REWRITE_HOST_CAPTURE.md)，不能使用 CSV 文件行号或按时间相邻猜测。每条记录含 `launch_id`、`device_ids`、`label`、`line`、`sha256`、`shape`、`dtype`、`observed_ns`。不含源路径、线程名称、运行时关联号、提示或张量数据。

一个调用可以对应多段设备记录，所有片段都必须直接且唯一引用同一个下发节点，来自同一物理 Rank。出现重复片段、缺少映射、跨组句柄或不匹配的下发区间时拒绝导出。再由[独立回放](../scripts/switch_rewrite_sites.py)检查每段的真实设备标签、步号、签名和覆盖范围。普通 SiLU 与乘法的两次 Python 分派无法证明设备导出了 `silu_mul`，也不能将两个不相符的设备标签拼成融合事件。无法独立核实时只保留局部调用诊断。

若原始设备记录是独立的 SiLU 和 Mul，只有运行时证明第二段直接消费第一段输出，才可按下列方式登记。同一调用只计一次，设备记录仍是两段。每个直接前驱都必须真实存在。无法观测这组依赖时，保留未关联的 CPU 调用证据。

~~~python
first = rec.device(silu_id, deps=[launch])
second = rec.device(mul_id, deps=[launch, first])
sites.link(launch, [first, second])
~~~

按[联合回放](SWITCH_REWRITE_MSPROF.md)中的 `--runtime-site silu_mul` 选项冻结模型文件，并为每组填入 `site_calls`。只有完整复核后，逻辑算子才能进入离线候选审查。

## 本地验证

~~~sh
python -B -X utf8 tests/switch_extras/switch_rewrite_site_capture_cases.py -v
~~~

[测试](../tests/switch_extras/switch_rewrite_site_capture_cases.py)在 CPU 上运行仓内 `baseline_gate` 和 [GatedBlock](../examples/switch_graph/modeling.py)。后者的外层输入是 `[3, 8]`，真实门控操作数是内部投影产生的 `[3, 64]`，验证器必须记录后者。另有独立的关联格式测试，不创建真实设备采样或性能回执。
