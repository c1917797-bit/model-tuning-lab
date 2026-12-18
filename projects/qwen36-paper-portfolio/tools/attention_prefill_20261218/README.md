# 昇腾 0.30 混合预填充的输出直写诊断

目标只消去一次 BF16 注意力结果的中间复制。未改变注意力计算量、KV 页写入、窗口、掩码、TND 分段或行归约次序。当前目录提供独立诊断插件和 CPU 接口测试。端到端验收以主运行器保留的真实请求和回执为准。

## 现场依据

yyp 的 Qwen3.8-27B BF16，vLLM 0.30.0+empty、vLLM-Ascend 0.30.0、torch-npu 2.10.0.post7。读取已装开源代码与屏蔽设备的算子签名，记录为 `exec-00000000000008e9`、`08ea` 和 `08f6`。首次在包目录内导入 torch 时，包内 platform.py 遮蔽了标准库，同一命令已换目录完成算子签名核对。文件摘要见 [插件](attention_prefill.py) 的 BACKEND_SHA、ADAPTOR_SHA。

- `attention/attention_v1.py` 第 994–1019 行在 A2 的因果 TND 路径通过设备适配器产生临时输出，然后复制到预分配的目标。该文件第 617–717 行的图捕获分支已使用显式工作区和 `.out`。插件沿用这个接口，仅覆盖非捕获、含预填充、使用分页 KV 的路径。保留原始 `forward` 及其最外层的别名赋值。
- `device/device_op.py` 第 175 行起的 BaseDeviceAdaptor 对 256 维、带页表的输入将同一组打分参数传给 torch_npu。插件沿用原生 `_get_fia_params`，一次调用不拆解码与预填充。每次独立取得当前形状的工作区，不假设前一步或其他流的工作区可复用。
- [已有分段反例](../../../../.agents/HANDOFF.md)中，真实混合批拆分使 49,152 个 BF16 解码字中的 1,269 个改变。[历史切片](../flashinfer_030_20261218/README.md)里，两个混合形状的完整 FIA 分别约占设备跨度的 11.82% 和 12.27%。本项只消除输出赋值，新增工作区查询仍可能抵消收益。不能据此推算整模收益。

## 使用与停止条件

在此目录执行 `python -B test_attention_prefill.py`。按[混合诊断运行器](../mixed_q38_20261218/mp_run.py)的约定将插件和三个 JSON 放在 mp_run.py 同目录。只由 MAIN 在有效授权下提交真机阶段。可先执行无设备计划检查。

```sh
python3 -B mp_run.py plan "$HELPERS" shadow.json
python3 -B mp_run.py plan "$HELPERS" verify.json
python3 -B mp_run.py plan "$HELPERS" direct.json
python3 -B audit_attention_prefill.py "$STAGE/candidate/q38_attention_prefill" verify --server "$STAGE/candidate"
```

1. [shadow](shadow.json) 可先做一次烟测。保留原生结果，在每秩遇到的首个合格纯预填充和混合调用上单独运行直写算子，按 int16 比对 BF16 所有位。
2. [verify](verify.json) 针对所有非捕获、非草稿的混合预填充调用。纯预填充与纯解码仍走原生。原生结果写入独立缓冲，候选直接写入实际输出，逐位相同后才返回候选结果。不接受未覆盖的混合调用。各秩独立记录传入打分的 KV 页宽，并与 K 和 V 的实际物理维度核对。按每 16 层一次刷新文件，出现首差立即刷新。审计器核对四秩同序、每 16 项几何一致及所有记录的逐位结论。缺少任何整步的检查还需和独立运行器的混合步数对齐。
3. 通过后才考虑 [direct](direct.json)。此时只发出一次打分，原位写入传入目标。用相同的审计命令，将最后一个参数改为 `direct`。该模式与 shadow 的适用范围包含合格纯预填充，单独记录覆盖。计时插件如需包住直写，应包在此插件外层，另从外层 Attention 或完整前向检查总耗时。
4. 一个目标调用每秩每行的赋值载荷为 6 × 256 × 2 字节。读写量、设备传输与核耗时仍需实测。四张卡的并行统计不能相加当作墙钟。只验证首帧不能证明长程无损，直写模式也没有逐调用数值验收。与原生同调度长程结果、自由放行完整输出、关闭诊断的配对计时及任务精度分别判定。若没有混合命中或无可重复净省，停止扩测。
