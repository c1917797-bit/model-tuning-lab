# q38_weave 0.2.2rc7 队列候选

**仅用于隔离实验。** 本版修正 rc4 的冷启动请求入队时序。已在 yyp 的原有 Python 3.12.16 环境中隔离安装，完成首批取队模拟。尚无 rc7 的 NPU 输出、全量精度或正式吞吐。实际交付继续使用 [0.2.0](../../INSTALL_020.md)。

[源码](src/q38_weave/) · [wheel](wheels/q38_weave-0.2.2rc7-py3-none-any.whl) · [验证范围和复现](../../../../tools/tokenweave_20261218/PAPER356.md)

在已安装原版 vLLM 和 vLLM-Ascend 0.30.0 的独立测试环境中执行以下命令。保留 [rc4 的服务配置和硬件条件](../0.2.2rc4/README.md)，同一 Python 环境只选一个 q38_weave 版本。

```bash
set -eu
sha256sum -c SHA256SUMS
python -m pip install --no-deps --no-index ./wheels/q38_weave-0.2.2rc7-py3-none-any.whl
export VLLM_PLUGINS="${VLLM_PLUGINS:-ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model},q38_weave"
```

用原服务命令启动。仅安装不启用。回退时关闭测试服务，在原环境中恢复原插件名单及版本，再启动。候选不会调整调度预算，不使用历史请求内容、时间窗口或输出作为决策条件。
