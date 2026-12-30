# 多 Rank 逐层采集的授权、激活和结算

[宿主](../scripts/switch_ascend_trace_host.py)将[状态工单](SWITCH_ASCEND_STATE.md)、[逐层控制器](SWITCH_ASCEND_TRACE.md)和[资源账本](SWITCH_ASCEND_SETTLEMENT.md)接到相同的受审同步 V1 引擎。只支持已审 vLLM Ascend 0.30.0、BF16、单机单 TP 组的多 Rank 文本请求。关闭图、MTP、前缀缓存和异步调度，短 Prefill 必须一次完成。0.23、拆分 Prefill、多 DP、PP、训练模式和额外计算补丁均不在此范围。

## 无卡准备

本地冻结报价或筛选工单。两个阶段使用各自独立的目录、工单、凭据和分配。用[接口准备工具](SWITCH_ASCEND_TRACE_INTERFACES.md)在私有新目录生成 `bindings.json` 并放入经核实的上游接口源码。仅保留调度方指定的物理设备顺序及对应的可见逻辑下标，禁止从历史环境推断授权。下列值由审核与调度方独立提供。

```python
import switch_ascend_trace_host as trace_host
import switch_ascend_trace_interfaces as interfaces
from switch_trial import digest

draft = interfaces.prepare(rootfs, private_review, ticket, ticket_sha256=ticket_pin)
contract = trace_host.prepare(
    old, new, private_review, ticket,
    ticket_sha256=ticket_pin, image=image, archive_sha256=package_pin,
    hardware_sha256=hardware_pin, physical=physical_csv, visible=visible_csv,
    resources=ordered_physical_ids, timeout_s=300,
)
review_pin = digest(contract)
```

准备阶段复读新旧检查点，核验目标短样本、模板、停止条件、适配绑定、镜像、观察包和脚本，冻结 TP 分片维度和物理映射摘要。不会启动服务。确认所有信息后，由现场调度方签发独立 `scope=ascend` 的新分配，`review_sha256` 必须等于 `review_pin`。授权还需覆盖每次独立启动、逐层复制、释放、预算和硬截止。价格、历史凭据和本地锁均不授予使用设备的权利。

## 授权后的执行

在受信 Linux 宿主中从同一提交显式调用。上层调度器负责独占、进程监督和外部强制截止。单次 RPC 时限不能替代总时限。主进程须能读取所有控制脚本，每个 worker 必须能加载已核验的观察包。

```python
if __name__ == "__main__":
    proof = trace_host.run(
        old, new, private_review, ticket,
        ticket_sha256=ticket_pin, shared=shared, grant=grant,
        grant_sha256=grant_pin, approve=authorize_operation,
        archive=archive, archive_sha256=package_pin,
        release="0.30.0", author=author, timeout_s=300,
    )
```

- 启动前复核官方镜像、额外源码、完整观察包与工单。每一次原生或适配重复都调用 `approve(operation)`，独立核实臂、轮次、运行时、绑定、一次性随机数、额度和上次结算后才返回请求摘要。禁止使用恒定批准或直接回传摘要的函数。
- 每次取得独立锁后创建全新引擎。原生臂核实适配挂钩完全关闭。适配臂仅接受[已有适配协议](SWITCH_ADAPTATION.md)允许的配置和上游接口。针对配置检查实际生效参数。针对上游接口，[实例观察器](../scripts/switch_ascend_trace_binding.py)核对已加载的 `Class.forward` 源文件、源码摘要、调用签名和实际命中次数。未观察到目标方法、模块绕过挂钩或参数不匹配均拒绝。挂钩仅计数和核对，不修改模型输出。
- 每个 Rank 都须报告进程、映射、观察包代码和绑定。主观察器先撤销，再逆序删除本次安装的适配挂钩，核实原始方法与先前挂钩未变。核对引擎、工作进程和模板后关闭进程组。结果仅触发独立审核，仍须按状态协议分别核验结果摘要和复核记录。
- `state-leases` 私有目录保留原始授权动作与每次进程证据，末条关联汇总、工单、结算和结果摘要。已确认退出的失败也按实际卡时结算。未确认释放时保留占用标记和隔离记录，由调度方核实，禁止自动清除或重试。原始记录不得推入 Git。

## 离线复现

运行 `python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_trace_host_cases.py' -v`。小型本地 BF16 文件用于冻结双模型和 TP2 工单。四 Rank 使用测试传输与 CPU 张量前向，检查实际钩子命中、错误参数、漏步、外部挂钩保留、锁与异常结算。这些检查不产生 NPU 逐层证据、正式性能或质量结果。
