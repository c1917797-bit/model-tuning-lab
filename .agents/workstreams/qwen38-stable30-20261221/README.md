# Stable30 维护交接

## 910B4 重建复验

本轮直接在 910B4 的干净 Git 工作树检出 `270c884ec3cce308e13a9c61e890286898121529`。以此处的[新实验记录](../../experiments/exp-20261221-qwen38-rebuild.yaml)和[新桥预检步骤](rebuild31-preflight/README.md)补充项目归档时的说明。原项目树保持不变。

- 使用正式版 vLLM 和 vLLM-Ascend 0.30.0、CANN 9.2.1，在空目录编译 15 个外置设备对象及 7 个桥。固定七块 QKV 设备输入经摘要核验后嵌入新桥，未重编这个 OPP 对象。编译路径变化使桥摘要发生变化。两组单卡探针及四卡原生、候选、原生复跑全部重新生成。
- 主仓 CannBot 工作流只取历史流程的 confirm 节点，由 Codex 桌面桥执行和复核。加载系统已安装的 PyYAML 后启动成功。确认任务一次通过。九个设备阶段分开准入，退出码均为零。部分服务进程退出时框架报告超时终止 worker，各阶段结束后的设备记录均显示四卡无残留。
- 对照为已有 QKV 加整批 GDN 图回放，候选为完整组合。固定每请求输出 16 个 token。以同一引擎交错执行四种方案，逐轮和汇总均按相同输出量的吞吐比计算。未使用历史时延补齐本轮。表中时延是平均每批毫秒数。

|每请求输入|BS|配对|对照|候选|合并吞吐增幅|最低单轮|
|---:|---:|---:|---:|---:|---:|---:|
|4096|1|6|1532.18|1145.77|33.72%|32.70%|
|4096|32|4|23717.57|17187.80|37.99%|37.55%|
|8192|1|6|2222.01|1647.43|34.88%|33.36%|
|8192|32|4|44868.49|32821.64|36.70%|36.43%|

整模 20 对全部达标，合并增幅 36.93%。长输入验证中比对了 93,239,967,744 个 QKV BF16 元素和 23,488 个输出 token，均无差异。逐卡核对归约、残差、窄批 GDN 的卷积和 SSM 状态。该结果只覆盖本次固定负载和检查路径。独立任务质量、生产服务和重启回滚仍未验证。

本轮外置包为 `qwen38-910-270c884e-verification.zip`。先比对实验记录的 SHA-256，解压到独立目录并将其绝对路径赋给 `EVIDENCE`。包内只保留复算所需的记录，不含模型、原始 token、动态库和可执行代码。以下命令使用本仓代码复算整模时延与检查四卡记录。私有原始验证日志继续由授权设备环境保存。

```bash
(cd "$EVIDENCE" && sha256sum --strict -c SHA256SUMS)
python -I -B projects/qwen38-stable30-20261221/bench/check23.py --require-30 \
  "$EVIDENCE/results/b4s" "$EVIDENCE/results/b4b" \
  "$EVIDENCE/results/b8s" "$EVIDENCE/results/b8b"
```

## 首次归档与历史对照

**适用问题**　复现论文或接入 Ascend C 算子时，独立计时有收益，整模增幅却不稳定。

- [维护者操作步骤](../../skills/ascend-operator-optimization/references/tp4-window-attribution.md)说明如何诊断。注册表继续使用 `ascend-operator-optimization`，避免同一问题分散到两个技能。
- [实验记录](../../experiments/exp-20261221-qwen38-stable30.yaml)记录真实环境、预定判据、通过范围、反例、证据摘要和下一步。原生 BF16 与 token 是这次的判据，早期 run-v10 的 FP32 判据和拒绝记录保持原样。
- [代码与构建](../../../projects/qwen38-stable30-20261221/README.md)对应提交 `ee7826e3b9389893ce562ad5f171497c0eb5d11a`。设备运行完成后才整理为此工作树，不能把这个归档提交当作原镜像版本。
- [工作流定义](length30.yaml)保留历史任务顺序和重试边界。原运行调用主仓 CannBot workflow harness，执行与验证请求由 Codex 桌面会话响应。重新执行要在当前授权环境绑定对应执行器。
- 验证顺序为源码完整性、离线反例、外置包重算，随后才考虑新的设备实验。离线检查器只读外置包，不执行其中的 Python。
- 本轮未上线。没有通过独立质量集、服务卸载和重启的验收。后续先对同版重建单独开关窄批 GDN，保留主对照，在相同输入和队列深度下再测。设备不足或精度不符时停止，不用历史成绩补齐。

## 本地验证

```bash
python -B scripts/verify_main.py
python -I -B tests/test_qwen38_stable_source.py -v
python -I -B tests/test_tp_matrix.py -v
python -I -B .agents/skills/ascend-operator-optimization/scripts/audit_tp_matrix.py --root "$EVIDENCE"
```

`EVIDENCE` 是完整历史包的解压目录，包含 SHA256SUMS。按档案校验重算的四组增幅依次为 38.657%、39.016%、35.664%、36.949%。一个纳秒越界、缺轮、版本混用、参考变化、worker 缺失或 token 不同都应拒绝。

## 主线合并记录

- 状态为 merged。主线父提交为 `fcbde0ee6e9e34824cf878a98c884d8527f6d96b`，已复核的工作分支提交为 `5431aa8f6ba0d5f9d522cb5de8dd7d877ea3457c`。
- 910B4 实测提交为 `270c884ec3cce308e13a9c61e890286898121529`。本次合并保留完全相同的项目树 `1e6e0021aff7b94e15cce6196519e4f21ea39243`。工作分支后续提交补充独立验证程序、测试与维护者记录。
- 合并范围限于实验代码和维护者技能。运行仍需显式启用，未对正式服务执行部署。
