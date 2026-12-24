# q38-weave 0.2.0 双档复核

仅完成安装栈入口检查。请在单独的原生环境和授权窗口内执行，不能沿用旧版性能与精度结论。

在相同的获准环境中按 [安装说明](../../README.md) 选择 `ARCHIVE=q38-weave/0.2.0` 并安装，保存 `RUN` 的值。基线进程使用未修改的安装版。原生插件名单按已验证的服务设置，启用候选时仅在其末尾增加 `q38_weave`。下列命令展示两档共用的服务参数。使用实际模型目录、已映射逻辑设备、空闲端口和原环境。先固定 `MODEL`、`PORT`、`LIMIT`、`ARM`。两次服务独立执行。

```bash
set -euo pipefail
: "${MODEL:?}" "${PORT:?}" "${LIMIT:?}" "${ARM:?}"
case "$LIMIT" in 33280|66048) ;; *) exit 2 ;; esac
export HCCL_DETERMINISTIC=true VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_PLUGINS=ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model
unset Q38_WEAVE_MODE Q38_WEAVE_DIR
case "$ARM" in
 A) ;;
 B) export PYTHONPATH="${RUN:?}/site${PYTHONPATH:+:$PYTHONPATH}"
    export VLLM_PLUGINS="$VLLM_PLUGINS,q38_weave"
    export Q38_WEAVE_DIR="$(mktemp -d)/q38_weave" ;;
 *) exit 2 ;;
esac
vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" --served-model-name qwen38-27b \
 --dtype bfloat16 --tensor-parallel-size 4 --seed 0 --max-model-len "$LIMIT" \
 --max-num-batched-tokens 8064 --max-num-seqs 32 --gpu-memory-utilization 0.94 \
 --no-async-scheduling --enable-chunked-prefill --enable-prefix-caching \
 --mamba-cache-mode align --enable-prompt-tokens-details --enable-logging-iteration-details \
 --mamba-ssm-cache-dtype float32 --kv-cache-dtype auto --language-model-only \
 --additional-config '{"enable_cpu_binding":false}' \
 --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":1}' \
 --compilation-config '{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2,4,8,16,24,32,48,64],"pass_config":{"enable_sp":false}}'
```

1. 先确认基线未加载候选，B 的四个 worker 都记录正确上限、PID、入口、VTC 绑定。检查真实混合批命中和回退。64K 另核对四秩权重记录。加载成功和实际接管需分开计数。
2. 在独立正确性进程中使用 `Q38_WEAVE_MODE=verify`。核对数值、状态、自由调度逐 token 和同调度原生逐项重算。任一关键项失败均保留首个分歧和回执。不要把校验耗时计入性能。
3. 在无探针的新进程按同一组冻结的两条热身和 32 条主测输入，各发独立流式请求同时放行。每条恰好 32,768 或 65,536 输入、512 输出，核对返回用量、终止及无重试。原始样本和逐帧响应留在原机。缺少原始输入时只能复现实验条件，不能宣称完全相同的记录。
4. 保留每轮原生和插件的输出 token 数、墙钟、TTFT、TPOT、E2E、服务退出和四秩记录。逐轮计算相对变化，再取三轮配对中位数。逐任务报告分数、绝对与相对损失和原对变错，原对变错必须为零。所有复验记录标注 wheel 摘要及测量协议。
