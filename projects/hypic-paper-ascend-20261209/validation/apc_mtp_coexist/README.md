# Q32 原生 APC 与 MTP1 共存诊断

本目录只验证按文档位置复用首层投影时能否避免影响同批的其他行。**完整模型跳过的行数为零。** 实验复用真实预填充中保存的模型激活，不缓存答案、采样或 logits。每次尝试都会额外独立执行原生整帧，所得耗时只能衡量诊断开销。

## 接管范围

- 以[本月 Q32](../../../../.agents/INFERENCE_GOAL.md)和[原生单轮记录](../../../qwen36-paper-portfolio/tools/q38_monthly_20261218/README.md)为准。固定 Qwen3.8-27B BF16，vLLM 与 vLLM-Ascend 0.30.0，TP4，原生 MTP1、APC、Mamba align、FP32 状态、解码图 FULL_DECODE_ONLY、分块预填充、同步调度。2 条常规预热之后 32 条同时放行，输入 32768、固定输出 512，纯文本。
- [现有自动插件](../../monkeypatch/hypic-prefix/hypic_prefix/scheduler.py)明确排除 APC 和 MTP。[早期首层投影](../../monkeypatch/hypic-ascend/hypic_ascend/core/projection.py)只允许纯预填充，部分帧保留原生 GEMM。这两条路径的保护均未修改。本目录提供独立的验证用入口，暂时只支持同一份 Q32 输入清单。
- 原生 APC 已覆盖前 16128 行。共享段只剩绝对位置 [16128, 16384) 的 256 行。第 2 条常规预热在该位置开始时，由每个 TP rank 从实际计算的首层归一化、QKVZ 和 BA 投影中保存这段输入与输出。仅绑定清单、实际 token、位置和设备输入全部一致的请求。每个模块都持有自己的私有副本。没有额外预热或固定请求放行顺序。
- 按实际 InputBatch 的 req_id_to_index 和 query_start_loc 确定新请求的物理行，包含其他请求正在解码的混合批。只在实际图外首块运行。图捕获、图回放、草稿、其余预填充块、后续状态写入、采样与调度器沿用原生路径。内部将纯文本生成 embedding 的多模态 runner 仍可命中，外部软提示、LoRA、多模态内容不参与实验。
- 在第 0 层对真实缓存段之外的全部物理行做紧凑计算，回填来源明确的缓存激活。按模块逐字节比较整个原始帧，包括保留的解码、草稿和填充行。若全部一致，将组装出的结果交给下游。若输入或任一输出行有差别，交还该模块原生输出。四秩只能对同一个真实请求和同一模块取交集计数。仅归一化通过、仅看见候选行、未接管、缓存读回一致均不能算作投影接管。
- 每个模块每轮最多可复用 8192 行。各模块行数不可相加当作少执行的上下文行。卷积、GDN、FA、MLP、MTP1 仍执行全部原生工作。本实验既不能证明 64 层 HYPIC，也不足以单独达到本月 +30%。Q64 真实共享量另见[输入核算](../../../sparse-prefix-ascend/APC_HEADROOM_030.md)。

## 复核方法

先执行以下 CPU 检查。测试需要 PyTorch，无需 vLLM 或 NPU。

```bash
python -B test_probe.py -v
```

正式服务安装目录保持原样。在目标机由授权 MAIN 调度器建立新的 B 证据目录。使用与可复核 A 完全相同的模型、启动参数、输入、客户端与原生插件。以下仅列 B 额外环境设置，假定当前目录为本目录，父启动器已经设置白名单，SITE 对应全新目录，INPUTS 是原机冻结的 qwen38-c32-frozen-tokens.json。

```bash
set -eu
umask 077
python3 -m pip install --no-deps --no-index --no-build-isolation --target "$SITE" .
export PYTHONPATH="$SITE${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_PLUGINS="${VLLM_PLUGINS:?preserve A whitelist},q38_apc_mtp"
export Q38_APC_MTP_DIR="$B/candidate/projection"
export Q38_APC_MTP_INPUTS="$INPUTS"
mkdir -m 700 "$Q38_APC_MTP_DIR"
```

也可以在隔离 site 中直接放置 q38_apc_mtp.py 和由 pyproject.toml 所列 general_plugins 入口生成的 dist-info。启动器若清理子进程环境，需要把以上变量写入实际服务 env。仅在 B 中加载。A 使用相同安装栈和同条件运行记录。原始请求、应答和设备张量留在原机。

双臂关闭、核验进程退出及设备释放后执行。每臂的 client 是常规 34 条 Q32 SSE 客户端输出目录。

```bash
python3 -B audit.py --trace "$B/candidate/projection" \
  --client "$B/candidate/client" --inputs "$INPUTS" \
  --source "$SITE/q38_apc_mtp.py" --reference "$A/native/client"
```

- 审计验证服务进程内四个不同 PID 和逻辑 0–3、物理 2–5 的集合，核对输入清单与源码摘要、原始 SSE、请求 ID、预热与 APC 数、真实并发覆盖、同一批内各秩真实投影接管。启动器还须核实租约、运行时、逐臂命令、图模式、设备归属、抢占与退出。若 A/B 使用不同的原生策略则不能配对。
- 退出码 1 表示证据错误，3 表示没有可计入的四秩投影接管，2 表示独立原生 HTTP 对照存在 token 差异。0 仅表示至少一条 TP4 投影接管及所提供的对照通过。没有提供 reference 时不会给出跨臂相同结论。完整流必须逐条核验，结合真实调度判因，不得改动数值门槛。
- 若只有部分模块或请求通过，按 tp4_reused_rows、mixed_spec_projection_requests、rank_request_rejections 分别记录。任何分歧都不得据此关闭在线对照。正式性能另行设计，禁止将本目录的双次计算当作优化版本测速。

## 已核实的实现入口

本次只读核对的 0.30 栈中，vllm_ascend/worker/model_runner_v1.py 的 _model_forward 位于原生 Mamba 拷贝之后，GPUModelRunner._preprocess 在 supports_mm_inputs 模式下会为纯文本提前生成 embedding。Qwen3_5DecoderLayer 第 0 层在无残差时调用单输入归一化。vllm_ascend/ops/gdn.py 通过 in_proj_qkvz 和 in_proj_ba 获取列并行投影。紧凑候选使用 vllm_ascend/ops/linear.py 的 AscendUnquantizedLinearMethod.apply 所调用的 torch.ops.vllm.unquantized_gemm，避免重复执行通信或重新切换权重。版本、形状或原生接口改变时需重新验证。
