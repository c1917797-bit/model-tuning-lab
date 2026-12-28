# q38_weave 0.3.0　按 vLLM 的设备分配运行

[下载 wheel](plugin/wheels/q38_weave-0.3.0-py3-none-any.whl) · [源码](plugin/src/q38_weave/) · [校验清单](SHA256SUMS)

这是安装在现有 vLLM-Ascend 之上的独立 monkeypatch。**物理卡号和排列由部署环境决定**。两个服务档位共用一个 wheel。安装后，在服务进程的 `VLLM_PLUGINS` 名单中追加一次 `q38_weave` 即可启用。无需修改框架文件或设置插件源码路径。

## 设备与适用范围

- 由平台或容器分配四张可用 NPU，沿用原生服务的设备可见性配置。插件不设卡号、不改映射、不申请设备。每个 worker 在 vLLM 初始化设备后读取当前逻辑设备，按该设备创建张量和流。TP rank 用于标识 worker。ACL 查询的物理编号仅用于日志，查询失败时会告警并记录 `physical=null`。设备切换或 runner 与实际设备冲突会报错。
- 使用可运行 Qwen3.8-27B BF16 的昇腾环境，Python ≥3.11，vLLM 与 vLLM-Ascend 均为 0.30.0。保留单个 TP4 组、V1 runner、原生 MTP1、APC、FULL_DECODE_ONLY、32 条序列和每批 8,064 token 的配置。插件仍会检查[框架源码指纹](plugin/src/q38_weave/vtc22.py)及模型结构，同版本的定制构建也可能无法加载。
- `--max-model-len 33280` 对应 32,768 输入加 512 输出，`66048` 对应 65,536 输入加 512 输出。按服务上限选择路径，切换时重启。64K 还会校验 [model.safetensors.index.json 的摘要](plugin/src/q38_weave/pack38.py)并启用权重常驻布局。可并发驻留的请求数取决于可用显存和 KV 容量。

## 安装和启动

先确认原生服务可用。在服务使用的 Python 环境中，从下载 wheel 的目录或本目录执行。若要同时保留两个版本，请分别安装到独立环境。

```bash
set -euo pipefail
wheel=q38_weave-0.3.0-py3-none-any.whl
if [[ ! -f "$wheel" ]]; then wheel="plugin/wheels/$wheel"; fi
echo "991f10ea3cb9dbe4fe1fda717dfc7247fe1983315b9ce7166f5f5621f2a967a1  $wheel" | sha256sum -c -
python -m pip install --no-index --no-deps "./$wheel"
python - <<'PY'
from importlib.metadata import entry_points, version
from importlib.util import find_spec
from pathlib import Path
for name in ("vllm", "vllm-ascend"):
    if version(name).split("+")[0] != "0.30.0":
        raise SystemExit(f"unexpected {name} {version(name)}")
ep, = (e for e in entry_points(group="vllm.general_plugins") if e.name == "q38_weave")
path = Path(find_spec(ep.name).origin).resolve()
if (ep.dist.version, ep.value) != ("0.3.0", "q38_weave:register") or path != Path(ep.dist.locate_file("q38_weave/__init__.py")).resolve():
    raise SystemExit("check q38_weave version or shadowing")
print(ep.dist.version, ep.value, path)
PY
```

以下 Bash 示例仅对本次启动启用插件。将 `MODEL` 改为本地模型目录。若已有原生插件名单则沿用它，否则示例使用参考服务的原生名单。先确认该名单适用于自己的环境。

```bash
set -euo pipefail
MODEL=/path/to/Qwen3.8-27B
LIMIT=33280  # 64K 档改为 66048
PORT=8000
base=${VLLM_PLUGINS:-ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model}
case ",$base," in
  *,q38_weave,*) plugins="$base" ;;
  *) plugins="$base,q38_weave" ;;
esac
env -u Q38_WEAVE_MODE -u Q38_WEAVE_DIR \
  HCCL_DETERMINISTIC=true VLLM_USE_V2_MODEL_RUNNER=0 VLLM_PLUGINS="$plugins" \
  python "$(command -v vllm)" serve "$MODEL" --host 127.0.0.1 --port "$PORT" --served-model-name qwen38-27b \
  --dtype bfloat16 --tensor-parallel-size 4 --seed 0 --max-model-len "$LIMIT" \
  --max-num-batched-tokens 8064 --max-num-seqs 32 --gpu-memory-utilization 0.94 \
  --no-async-scheduling --enable-chunked-prefill --enable-prefix-caching \
  --mamba-cache-mode align --enable-prompt-tokens-details --enable-logging-iteration-details \
  --mamba-ssm-cache-dtype float32 --kv-cache-dtype auto --language-model-only \
  --additional-config '{"enable_cpu_binding":false}' \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":1}' \
  --compilation-config '{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2,4,8,16,24,32,48,64],"pass_config":{"enable_sp":false}}'
```

## 确认生效与停用

1. **加载**　四个 worker 应各打印一次 `q38_weave 0.3.0 max_model_len=… pid=… dir=…`。可在另一终端执行 `curl -fsS http://127.0.0.1:8000/v1/models` 检查服务是否就绪。
2. **命中**　发送多条能让预填充与解码共存的长请求。逐个检查日志给出的目录。查看 `vtc22/vtc22-*.jsonl` 内的 `rank`、`logical`、`physical`、`bound` 以及 `mixed` 事件的 `hits` 和 `fallback`。投影路径要求混合批总行数为偶数，范围为 7,168 到 8,064，且至少一条请求的本步查询长度超过 256。首次命中后可在 `rank-*.jsonl` 查看投影事件。64K 的常驻记录位于相邻的 `q38_resident38/`。单个短请求可能不会命中。加载日志本身不能证明提速。
3. **停用**　正常关闭自己的服务，从原生插件名单中移除 `q38_weave` 后用原命令重启。若原先没有设置名单，恢复未设置的状态即可。无需卸载 wheel。

## 已验证范围

2026-12-28 在 yyp 单独安装原始 0.3.0 wheel，未给插件注入源码路径。使用原生 MTP1、APC、FULL_DECODE_ONLY，每个服务各 4 条并发混合请求，单条输入 16,384、输出 16。两个服务配置均实际接管了 7,170 行的投影。以下只是安装和混合路径检查。

| 服务上限 | 四秩 GDN 直写合计 | 64K 权重往返 | 结果 |
|---:|---:|---:|---|
| 33,280 | 1,344 | 不适用 | 4 条完整结束 |
| 66,048 | 576 | 692 | 4 条完整结束 |

两次 TP4 的可用物理设备均为 2–5。另在现有容器仅暴露非连续子集，实际逻辑 0、1 对应物理 3、5，索引张量均落在选定设备。此项不运行 TP4 模型。该机器反序设置可见设备时原生运行时未返回四个设备，尚未进入插件映射，不可用此方法强制调整卡序。两次服务正常退出，进程资源跟踪器报清理告警，复查四卡均无运行进程。

[原机回执摘要](../../../../../.agents/experiments/exp-20261228-tokenweave-portable-030.yaml) · [上一版 0.2.0 送测范围](../0.2.0/README.md)。尚未在其他物理四卡组运行整模或重做 0.3.0 的三轮性能及全量精度。0.2.0 的成绩仅适用于原版本。

## 离线复核

在本目录运行 `sha256sum -c SHA256SUMS` 核对构建配置、八个源码模块及 wheel。在完整仓库中可执行 `python -B ../../../tools/tokenweave_20261218/test_device371.py`。该[测试](../../../tools/tokenweave_20261218/test_device371.py)模拟从八个物理编号中选四个的 1,680 种排列，检查逻辑设备、ACL 查询失败和设备冲突等分支，并对照关键计算路径。模拟结果不能证明其他硬件的兼容性、吞吐收益或数值精度。
