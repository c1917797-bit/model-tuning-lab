# Ascend 观测插件的独立交付

[打包工具](../scripts/switch_ascend_delivery.py)复用维护者的确定性 ZIP 格式。版本 `1.5.0` 包含[工作进程探针](../scripts/switch_ascend_probe_worker.py)、[独立采集插件](../scripts/switch_ascend_profile_worker.py)、[逐层状态观察器](../scripts/switch_ascend_trace_worker.py)、[物理页读取](SWITCH_ASCEND_TRACE_READER.md)、[分片合并](SWITCH_ASCEND_TRACE_MERGE.md)、[Rank 通信](../scripts/switch_ascend_trace_rpc.py)、[上游调用核对](../scripts/switch_ascend_trace_binding.py)、[分块调度核验](../scripts/switch_profile_chunks.py)、`README.md` 和 `MANIFEST.json`。清单固定脚本、说明、[已核对的软件版本及源码摘要](../configs/switch_ascend_images.json)和每个入口。仅在原审阅版本构建。变更脚本后应重新构建、独立核对和批准整包摘要。

## 构建和核对

在仓库根执行本地命令。输出目录须为仓外新目录，已有目录不会被覆盖。第二条命令使用审核方独立保存的完整 ZIP 哈希，最后一项是目标脚本所在目录。若仅检查归档可省略 `--scripts`。

```sh
python -B -X utf8 scripts/switch_ascend_delivery.py --out PRIVATE_NEW_DIR
python -B -X utf8 scripts/switch_ascend_delivery.py --verify PRIVATE_NEW_DIR/mst-ascend-observers-1.5.0.zip --sha256 APPROVED_DIGEST --scripts scripts
```

构建机清单与审核机清单均应在同一提交下重建。接收方核对外部摘要及逐字节重建结果后，才可在私有临时目录使用包内 `mst-ascend-observers-1.5.0/scripts`，或复核现有脚本目录中同名的八个源文件。修改文件、追加入口、摘要不符或符号链接均须停止。核验不接入设备，也不签发运行授权。不要覆盖框架、安装全局导入钩子或将分析目录和原始输出写入 Git。

## 授权后的使用边界

- 插件默认关闭，导入不会加载设备库或创建工作进程。独立授权的控制端显式安装实例级方法包装。[逐层观察器](SWITCH_ASCEND_TRACE.md)使用独立引擎。多 Rank 逐层采集限于复核过的 V1 0.30.0 实现，入口见[计费宿主](SWITCH_ASCEND_TRACE_HOST.md)。控制端保留与该提交一致的所有依赖。包内仅提供工作进程代码。
- [固定批观测](SWITCH_ASCEND_PROBE.md)和[Profiling](SWITCH_ASCEND_PROFILE.md)分别使用独立引擎。关闭时逐 Rank 核对原方法、标志和已释放资源。质量采集单独观察实际运行状态。若新优化臂另有计算补丁，需独立审核其工件和绑定。
- 故障后尝试撤销本会话的覆盖，保留失败记录，关闭隔离引擎并确认账本结清。必要时在不含插件的路径上重启。原生结果、实际激活和原地回退均须独立核对。观测插件本身不构成推理性能优化、质量通过或设备验收证据。

本地测试 `python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_delivery_cases.py'` 会在隔离 Python 子进程中从 ZIP 导入八个模块，停用 site 包和仓库导入路径，核实没有载入模型或设备库，并检查目录保护、摘要和内容漂移。
