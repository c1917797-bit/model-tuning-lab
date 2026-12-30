# TP4 状态采集的 CPU 回环预检

用于单独判断四个 Rank 能否通过 PyTorch Gloo 调用本仓库的 `switch_ascend_trace_rpc.Gather`。仅在获准的 Linux CPU 工作区运行，使用已有的 PyTorch、NumPy 和仓库源码。无需模型、设备、vLLM 或推理服务。脚本没有远端目标、服务地址或自动安装选项。

```sh
python3 -I -S -B scripts/switch_ascend_gloo_preflight.py --timeout-s 60
```

- 控制进程只使用标准库。四个隔离子进程各绑定一个允许的逻辑 CPU，禁用后端自动加载并阻止导入 `torch_npu`，只加载当前解释器的包路径及同目录脚本。若依赖用户站点、启动钩子或自定义库路径，预检可能返回失败。不要为通过预检而放宽隔离。
- 仅允许 Linux 回环设备 `lo`。私有临时目录中的 FileStore 只负责进程会合。固定长度的校验头和实际张量均经过 Gloo 的 `all_gather`，不会降级到文件传输。
- 用已知逻辑张量切出四份分片，在推理模式下重组 BF16 的 K/V、Q/K/V 分组卷积状态和 FP32 的递归状态。中途故意让 Rank 2 提交不同层号，要求四个进程在发送张量前拒绝并能继续处理下一帧。每个进程逐位比较，控制进程核对进程身份、结果摘要、代码摘要和 PyTorch 版本。
- 超时可设 1 至 120 秒，包含拉起进程和导入依赖。子进程另设闹钟。任一进程异常或超时，控制进程只清理自己拉起的进程，回收和删除临时目录后退出。

仅退出码 0 且 `status=passed` 才表示该解释器下四进程回环通信、两帧重组、层号错位拒绝及进程组销毁均通过。输出的 `pins` 用于核对脚本版本，不能据此认定已验过现场框架源码。结果限定为 `offline_cpu`，不证明真实 vLLM 工作进程激活、模型精度、设备性能或卡资源释放。

| 状态或原因 | 排查方向 |
| --- | --- |
| `unavailable` | 系统不支持指定 Linux 回环条件。 |
| `timeout` | 检查 CPU 配额、导入耗时和集合通信阻塞。 |
| `failed` 且 `import` 或 `os_or_affinity` | 检查隔离解释器能否加载已有包、工作区权限及 CPU 亲和性。 |
| `failed` 且 `runtime_or_gloo` 或 `trace_contract` | 检查 Gloo TCP 回环支持、张量校验和代码版本。 |

## 离线反例复现

```sh
python -B -m unittest discover -s tests/switch_extras -p 'switch_ascend_gloo_preflight_cases.py' -v
python -B -m unittest discover -s tests/switch_extras -p 'switch_ascend_trace_group_cases.py' -v
```

Windows 的 PyTorch 2.8.0+cpu 可以报告 `is_gloo_available() == True`，同时在 `ProcessGroupGloo.create_device(hostname="127.0.0.1")` 抛出 `unsupported gloo device`。此时独立 FileStore 测试仍能用四个真实 CPU 进程验证同一张量夹具，Gloo 保持待验。控制器反例覆盖环境污染、缺失或错序 Rank、重复 PID、摘要不一致、部分启动失败和超时清理。所有这些结果都不能代替 Linux Gloo 命令的实跑结果。
