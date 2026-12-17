# GDN Layer Replay · v1

2026-12-17 · yyp 物理 2–5 · [独立 monkeypatch](monkeypatch/) · [长程验证](reports/GDN_DECODE_REPLAY.md) · [三轮配对和复现](reports/GDN_REPLAY_PAIRED_MTP1.md)

在 Qwen3.8-27B BF16、vLLM 与 vLLM-Ascend 0.30.0、TP4 原生 MTP1、32768/512、BS32 条件下，相对无增量插件的原生服务，输出吞吐三轮分别提升 **10.43%、11.45%、10.40%**。配对中位提升 **10.43%**。TTFT 中位缩短 0.016%，TPOT 缩短 16.52%，E2E 缩短 10.83%。首轮 TTFT 增加 0.09%，没有稳定的首 token 收益。实验未达到 15% 的任务评测条件。

插件通过 vLLM 通用入口在本进程包装执行路径。仅当 32 个请求各有 1 个草稿、每条安排 2 行时启用。保留前四个满批步，第五步捕获 48 个线性注意力解码层的原生算子及通信。后续更新输入和状态元数据再回放。混合预填充、非满批、全注意力及草稿模型沿用原生路径。没有跨请求复用正文或改写递推公式。该收益单独归因于图回放。

## 安装和退出

仅限已核验的四卡、同步 eager、FP32 SSM 组合。运行前核对[报告](reports/GDN_REPLAY_PAIRED_MTP1.md)中的原生参数。源码和元数据保存在 `monkeypatch/`。先安装同栈框架，再从项目根目录执行以下命令。

```bash
T=$(mktemp -d)
python3 -m pip wheel --no-build-isolation --no-deps --wheel-dir "$T" ./monkeypatch
python3 -m pip install --no-deps --no-index --target "$T/site" "$T"/gdn_layer_replay-*.whl
sha256sum "$T/site/gdn_layer_replay.py"
```

仅在 B 服务子进程中设置以下变量并重新启动原服务。基线保留原始白名单和 Python 搜索路径，不设置回放开关。这里给出已实测环境的白名单，其他环境需要先核对框架自带的入口。

```bash
BASE=ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model
export PYTHONPATH="$T/site${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_PLUGINS="$BASE,gdn_layer_replay"
export GDN_REPLAY=1 GDN_REPLAY_RECEIPTS="$T/workers"
```

撤销时退出服务，恢复原来的环境再启动。不能在已挂接的进程内仅改环境变量来撤销。其他缓存布局、模型、投机策略、图模式或多实例服务尚未验证。长程通过的范围是同调度逐项对照，跨调度输出会变化。未获生产部署或任务精度结论。

## 归档指纹

- 实测 Python 模块的 SHA-256 为 `1b3db6e3d8a6f526aa246c1f92deba65a6203d8824b3ec9ac1600ed635599a1f`。
- 已打包的 `gdn_layer_replay-1-py3-none-any.whl` SHA-256 为 `b4230788c88b5fa3b27adbb3558936b75e49e437cf8f3c39a1c8d1ce49e443ed`。实测采用相同 Python 源文件及插件入口的独立安装目录。重新构建得到的 ZIP 时间戳可能不同。
- 共享原机测试工具仍在 [validation](../hypic-paper-ascend-20261209/validation/)。插件本身不依赖这些文件。原始请求、输出、张量和模型均未随包交付。
