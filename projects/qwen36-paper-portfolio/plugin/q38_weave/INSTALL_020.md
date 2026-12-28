# q38_weave 0.2.0 安装与回退

[下载已测 wheel](../../releases/q38_weave/0.2.0/plugin/wheels/q38_weave-0.2.0-py3-none-any.whl) · [本版源码](../../releases/q38_weave/0.2.0/plugin/src/q38_weave/) · [性能和精度实测](../../reports/Q38_WEAVE_020_RELEASE.md)

在已安装 vLLM 和 vLLM-Ascend 0.30.0 的服务环境中加载单一 wheel。使用已测 **0.2.0**，Git 仓库开发目录的 src 对应 0.2.1，交付压缩包内的 plugin/src 对应 0.2.0。两档共用一个入口，保留原生 MTP1、APC 和解码图。无需克隆仓库或设置插件源码路径。

## 1　核对原生服务

先确认原有 `vllm serve` 可以运行。已验证的环境是 Qwen3.8-27B BF16，Python 3.12.16，CANN 9.2.1，4 张 910B4，物理 2–5 映射逻辑 0–3。需要 TP4、`--max-num-seqs 32 --max-num-batched-tokens 8064`、`VLLM_USE_V2_MODEL_RUNNER=0`、`HCCL_DETERMINISTIC=true`。完整服务参数见[复现命令](../../reports/Q38_WEAVE_VALIDATION.md#reproduce-020)。框架源码、模型结构和设备映射有运行时校验。其他硬件或不同构建需重新验证。

**设备映射是硬性条件。** 0.2.0 在 worker 内检查 TP 秩 0–3 的物理编号依次为 2、3、4、5。先从获准的容器和驱动确认映射。仅把四张任意卡重编号到逻辑 0–3 不能满足检查。

| 原生配置 | 工作负载 | 启用分支 |
|---|---|---|
| `--max-model-len 33280` | 32,768 输入 + 512 输出 | 混合预填充投影、跨卡重叠和 GDN 合并写出 |
| `--max-model-len 66048` | 65,536 输入 + 512 输出 | 共用上述路径，另有权重常驻布局和形状检查 |

启动时按服务上限选择。换档时重启服务即可。64K 依赖可用显存和自动分配的 KV 容量，保持实测的 `--gpu-memory-utilization 0.94`，不要加入固定块数。整批 32 个 HTTP 请求并发不保证同时驻留 32 个请求。

## 2　安装一次

在解压后的 `plugin/wheels/` 或下载 wheel 的目录，用运行服务的 Python 执行。建议使用只服务于本次部署的虚拟环境，清除其他版本插件的源码路径。下面会在该环境中覆盖同名旧包，保留 vLLM、vLLM-Ascend 和依赖版本。

```bash
set -eu
wheel=q38_weave-0.2.0-py3-none-any.whl
echo "044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f  $wheel" | sha256sum -c -
python -m pip install --no-deps --no-index --force-reinstall "./$wheel"
python - "$wheel" <<'PY'
from importlib.util import find_spec
from pathlib import Path
import sys, zipfile
from importlib.metadata import entry_points
ep, = [e for e in entry_points(group="vllm.general_plugins") if e.name == "q38_weave"]
if (ep.dist.version, ep.value) != ("0.2.0", "q38_weave:register"):
    raise SystemExit("unexpected entry point")
entry = Path(ep.dist.locate_file("q38_weave/__init__.py")).resolve()
if Path(find_spec("q38_weave").origin).resolve() != entry:
    raise SystemExit("q38_weave is shadowed on sys.path")
with zipfile.ZipFile(sys.argv[1]) as wheel:
    modules = [p for p in wheel.namelist() if p.endswith(".py")]
    if len(modules) != 7 or any(Path(ep.dist.locate_file(p)).read_bytes() != wheel.read(p) for p in modules):
        raise SystemExit("installed source differs from wheel")
print(entry)
print(ep.dist.version, ep.value)
PY
```

## 3　追加插件名后按原命令启动

新开服务进程，在该进程的原生插件名单上追加一次 `q38_weave`。以下默认名单来自 yyp，若已有自己的原生名单，请保留它。无需设置 `Q38_WEAVE_DIR` 或 `Q38_WEAVE_MODE`。

```bash
unset Q38_WEAVE_MODE Q38_WEAVE_DIR
base=${VLLM_PLUGINS-ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model}
case ",$base," in
  *,q38_weave,*) export VLLM_PLUGINS="$base" ;;
  *) export VLLM_PLUGINS="${base:+$base,}q38_weave" ;;
esac
```

执行原来的 `vllm serve`。若使用继承系统包的虚拟环境，确认启动解释器与安装解释器一致。若原有 `vllm` 脚本的首行指向外层 Python，可用 `python "$(command -v vllm)" serve` 加上原参数。

## 4　确认生效和回退

- 四个 worker 应各输出一条 `q38_weave 0.2.0 max_model_len=… pid=… dir=…`。没有这四条日志时先查 Python 环境、插件名单和版本。
- 发送包含预填充与解码的混合批。在各自日志所示目录下检查 `vtc22/vtc22-*.jsonl` 中的 `bound`、`mixed`、`hits` 和回退计数，以及 `rank-*.jsonl` 的投影事件。64K 的常驻记录在相邻的 `q38_resident38`。仅有加载日志无法证明实际加速。
- 回退时关闭自己的候选服务，在保留原生设置的新终端里按原命令启动，名单中不含 `q38_weave`。若最初未设置名单，恢复未设置的状态即可。该版本没有显式启用时不修改 worker。无需改写框架文件。
