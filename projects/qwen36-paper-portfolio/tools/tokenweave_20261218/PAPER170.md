# MMLU 批量评测的准入与交接

[前序单并发](PAPER168.md) · [本次回执](../../../../.agents/experiments/exp-20261224-tokenweave-mmlu-batch.yaml) · [控制器](queue170.py) · [独立回读](read170.py)

2026-12-24 11:35 UTC 检查点。用户要求三天内完成。当前 yyp 的授权截止 12 月 26 日 09:03:02 UTC，仍按较早的设备截止执行。每阶段独立按 MAIN 申请、释放 2–5 卡，不改变共享锁。

- 32K 单并发已核对 512 题，A、B 各 199,474 个输出 token 完全相同，首行冻结分数均为 27/512，479 条未解析。末行诊断均为 405/512。64K 第 016 批的插件组仍在执行。历史单并发数据全部保留。
- 单并发 128 题的一个服务近期约需 15–24 分钟。换用单次 HTTP 提交多条原始 token 序列的独立批量实验，从第 1 题重新配对。不会用单并发的题补齐，也不把这个输入协议用于正式性能。并发可能改变排批与答案，结果需单列。
- 两档原始目录的 14,042 题都已核对，输入各 10,162,972 个 token，每题 258–3,151。共 438 批各 32 题，尾批 26 题。两档有序请求摘要均为 `99c548a9c4e5a57740829b05753be9bb5cc65f155387c73c60e7e6dfb829fe45`。原题长度、关闭思考、贪心、正常 EOS、最大生成 2,048、原始判分器不变。另记末行诊断，不增加判分信用。
- 每档各 38 个阶段，首批 128 题，中间 36 组各 384 题，尾批 90 题。按 A32、A64、B32、B64 逐个释放。每批校验请求、服务回显的输入 ID、选择顺序、输出 ID、终止原因和用量。每个服务另发一个不计分的结束请求。逐题检查原对变错，不能用新增正确抵消。单轮成绩及未完整判分的片段都不算最终通过。
- 上卡前发现原重解码器一次最多 128 条。旧候选控制器仅在等待，核实身份且无子进程后退出。新控制器按 128 条拆分离线复核。用两档各 384 条真实回答实测，每档 147,434 个 token 重解码与原文一致，分别花 27.646、28.160 秒。两档旧包继续冻结，本实验不证明其他构建的精度。

## 恢复与核验

当前窗口为 `/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-48h-20261224T090302Z.xcQBvQAK`。调度目录为其下的 `tw170-batch.8gufva77`。核对启动时钟、queue.log、drained.json、failure.json、terminal.json 与各阶段实际 owner。PID 2610982 的启动时钟为 716797627。前序两档 016 完整配对、验签、服务退出后，才允许回收自身空闲的旧串行控制器。禁止按裸 PID 终止、重复启动或改写原始文件。首批完成前不声明速度或通过。

在 yyp 仓库根目录仅对已闭合的批次执行下列只读复核。后续批次起点为 14、17、20，依此至 122。保留完整应答在原机。

```bash
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 PYTHONDONTWRITEBYTECODE=1
F="$PWD/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
D="/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr"
Z="/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-48h-20261224T090302Z.xcQBvQAK/tw170-batch.8gufva77"
(cd "$D/tw151-q32.5V4GBBzv" && /usr/bin/python3.11 -B "$F/read170.py" "$Z" 32 13)
(cd "$D/tw142-queue.utN3uESI" && /usr/bin/python3.11 -B "$F/read170.py" "$Z" 64 13)
```
