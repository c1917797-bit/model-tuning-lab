# 在已安装的 vLLM-Ascend 0.30.0 上复验 HYPIC

[固定源码](../../deliveries/hypic-prefix/0.2.0.dev1/source/) · [构建与独立安装](../../deliveries/README.md) · [完整报告](https://github.com/c1917797-bit/model-tuning-lab/blob/101a724f9805cc2cd366dc10d22188c6a6e480df/projects/hypic-paper-ascend-20261209/reports/HYPIC_AUTOMATIC_PREFIX_030.md) · [精度与失败边界](https://github.com/c1917797-bit/model-tuning-lab/blob/101a724f9805cc2cd366dc10d22188c6a6e480df/projects/hypic-paper-ascend-20261209/reports/HYPIC_AUTOMATIC_QUALITY_030.md)

**适用场景**为单一信任域的同位置热前缀。历史 yyp 四张 910B4，Qwen3.8-27B BF16，vLLM 和 vLLM-Ascend 0.30.0，TP4。两组均关闭 MTP、APC。固定 32,768 输入，共享前 16,384 个 token。预热两条后，40 个请求按 16、16、8 分波，每请求固定输出 1,024。每组同一服务三轮。用户自备同分布输入可以复验方法，换数据、调度、硬件或插件版本后必须重新计量。该结果不适用 BS32 MTP1 基线。

## 1　启动服务

先按[构建说明](../../deliveries/README.md)安装到独立目录并保存 `RUN`。确认模型与设备授权，单机四卡运行。用两个干净的 shell 依次运行 A 和 B。先执行 A 的三轮客户端后关闭并确认释放，随后执行 B。每次启动前导出实际的 `MODEL`、`RUN` 和 `ARM=A` 或 `ARM=B`。原生组使用干净环境，避免全局安装同名插件。

```bash
set -euo pipefail
umask 077
: "${MODEL:?}" "${RUN:?}" "${ARM:?}"
flags=()
unset X_PREFIX_DIR HYPIC_ACTIVE_PID HYPIC_TRACE HYPIC_TRACE_DIR
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
case "$ARM" in
 A) ;;
 B) export PYTHONPATH="$RUN/site${PYTHONPATH:+:$PYTHONPATH}"
    if [[ -n "${VLLM_PLUGINS:-}" ]]; then export VLLM_PLUGINS="$VLLM_PLUGINS,hypic_prefix"; fi
    export HYPIC_TRACE=1 HYPIC_TRACE_DIR="$RUN/trace-B"
    flags+=(--enable-hypic) ;;
 *) exit 2 ;;
esac
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --served-model-name qwen38-27b \
 --dtype bfloat16 --tensor-parallel-size 4 --seed 0 --max-model-len 40960 \
 --max-num-batched-tokens 40960 --max-num-seqs 32 --gpu-memory-utilization 0.90 \
 --enable-chunked-prefill --no-enable-prefix-caching --mamba-cache-mode none \
 --enable-prompt-tokens-details --enable-logging-iteration-details \
 --mamba-ssm-cache-dtype float32 --kv-cache-dtype auto --language-model-only \
 --additional-config '{"enable_cpu_binding":false}' --async-scheduling \
 --compilation-config '{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,4,8,12,16,24,32],"pass_config":{"enable_sp":false}}' \
 "${flags[@]}"
```

B 的日志应有 `HYPIC enabled: TP4, automatic prefixes, 2 slots, APC and MTP off`。仅有日志不能证明命中。使用不存在的全新 trace 目录。根据 HTTP 请求标识核对 `scheduler.jsonl` 中的 hot 和四个 `worker-*.jsonl` 中对应的 restore。历史每轮正式命中 40/40。跟踪会写入请求标识和前缀摘要。原始请求、归档数据和跟踪记录只保留在获准机器。

## 2　客户端和审计

仓库根目录执行。客户端在另一个终端使用相同的 `RUN`、`ARM` 和 `MANIFEST`。输入为本机 JSON 文件，唯一必需字段 `prompts` 是 42 个 token ID 数组，前两项用于预热。所有数组长 32,768，共享前 16,384 项，使用不同后缀。若没有历史输入，可在本地用模型分词器准备同格式清单。不要把合成负载记为原样本复现。

```bash
set -euo pipefail
umask 077
: "${RUN:?}" "${ARM:?}" "${MANIFEST:?}"
V=examples/hypic-prefix-replay
python -B "$V/fixed_prefix_waves.py" --url http://127.0.0.1:8000 --model qwen38-27b \
 --manifest "$MANIFEST" --output "$RUN/$ARM" --rounds 3
```

两组都完成后，用同一份清单复核 SSE、每轮 40,960 个有效输出和逐请求差异。历史客户端和审计程序原样来自 `101a724f`，仅依赖 Python 标准库，独立于 wheel。

```bash
python -B "$V/audit_fixed_prefix_waves.py" "$RUN/A" "$RUN/B" "$MANIFEST" > "$RUN/paired.json"
python -B "$V/audit_hypic_auto_repeat.py" "$RUN/A" "$RUN/B" "$MANIFEST"
python -B - "$RUN/paired.json" <<'PY'
import json, sys
from statistics import mean
with open(sys.argv[1]) as f:
    pairs=json.load(f)["pairs"]
assert len(pairs)==3
for key in ("output_tokens_per_s","ttft_s","tpot_s","e2e_s","wall_s"):
    a,b=[mean(p[arm][key] for p in pairs) for arm in "AB"]
    print(key, round(a,5), round(b,5), f"{(b/a-1)*100:+.2f}%")
PY
```

## 3　历史回读与判定

2026-12-24 在 yyp 重读历史响应。采用三轮各指标均值的相对变化 **B/A−1**。延迟为负代表缩短。每组先后执行，未消除跨服务时段漂移。

| 指标 | A | B | 相对变化 |
| --- | ---: | ---: | ---: |
| 输出 token/s | 118.8110 | 164.0356 | +38.06% |
| TTFT 秒 | 41.1791 | 22.8595 | −44.49% |
| TPOT 毫秒 | 约 78.6 | 约 63.1 | −19.66% |
| 请求 E2E 秒 | 121.5880 | 87.4575 | −28.07% |

每轮分别有 27、24、24 条正式响应存在差异。自动前缀长回答未通过逐 token 无损。原论文的跨位置非连续片段尚未由此证明。先检查输入、调度和恢复状态，再判断性能和精度。客户端审计不代替四秩激活检查。

复核失败时保留新旧清单、客户端退出码、服务及 worker 记录。回退时关闭候选服务并确认四秩释放，换新 shell，以 A 的原生环境重启。确认没有 HYPIC 标记且真实请求可完成。
