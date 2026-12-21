# Stable30 维护交接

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
