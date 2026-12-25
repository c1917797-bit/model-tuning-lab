# yyp 双档 MMLU 续期与跨窗口去重

[回执](../../../../.agents/experiments/exp-20261225-tokenweave-next-window.yaml) · [第 071 组拒绝](PAPER194.md) · [窗口生成](make195.py) · [接续进程](resume195.py) · [独立读证](review195.py)

用户于 2026 年 12 月 25 日续期。新窗口为北京时间 12 月 26 日 17:03:02 至 12 月 28 日 17:03:02，共 172,800 秒。物理 2–5 映射逻辑 0–3。沿用 MAIN 共享轮转，每阶段退出并释放，保留其他作业。新配置放在独立目录，旧窗口、进程和已签收的文件均保留。启动和截止同时核对目标 UTC、启动时钟、boot ID 与用户身份，预留清理时间。

## 哪些任务可以继续

- Qwen3.8-27B BF16，vLLM 与 vLLM-Ascend 0.30.0，TP4，MTP1、APC、FULL_DECODE_ONLY。MMLU 用原题长度，32K 与 64K 为服务配置。原生 A 保持安装版，B 增加 q38_weave 0.2.0，measure，HTTP 列表最多 32 条，思考关闭，贪心，正常 EOS，输出上限 2,048。
- 双档各核至第 071 组，含旧版 896 题和统一版 6,912 题。第 9134 题的 32K 拒绝保留。补齐目录也不能把该版本签为无损。
- 13:06:27 UTC 新进程进入待命。旧 S194 控制器继续执行。新进程只有在旧进程已退出、旧回执证实按预算结束或目录已满、新窗口已开启三者同时满足后才接续。对未评分的旧实例、缺少终态、缺口和重复执行停止并保留现场。不会重新运行已完成的组。
- 旧窗口在组中间结束时按 A32、A64、B32、B64 的前缀核对。若只有 A 完成，先复核原 A 的 HTTP、退出、评分和执行计划。只允许授权窗口摘要不同。将 A 的评分、日志及清单复制到新组目录，原输出仍从原机旧目录核对，只请求缺少的 B。跨窗口对照仅供精度，不能据此签署性能。
- 最终用 439 包目录校验请求顺序和每一题，分列 896 与 13,146，保留全部逐题损失与拒绝。只在实际存在全量回执时报告完成。

## 已验证范围

MAIN 配置读取通过。第 074 组每档 384 题、末组每档 90 题均通过真实计划预检。提前申请的时钟检查被拒绝。在独立检查目录重读原机第 074 组 32K A 的 384 题，输出共 29,513 个 token，冻结正确 257 题，评分文件逐字节相同，没有重发推理或写入正式目录。新窗口尚未开始，不能把待命视为已完成实际交接。

在原机只读检查时使用下列命令。不要重启已有控制器。

```sh
set -eu
N="/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-48h-20261224T090302Z.xcQBvQAK"
L="/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-48h-20261226T090302Z.78m6y5ZG"
T="$N/tw194-tail.zBLXxjqe"
U="$L/tw195-resume.4gXHL2fW"
(cd "$L" && sha256sum --quiet -c launch.sha256)
(cd "$U" && sha256sum --quiet -c launch.sha256)
cmp "$L/tw195-claim.json" "$U/identity.json"
for d in "$T" "$U"; do
  cat "$d/identity.json"
  grep '^{' "$d/queue.log" | tail -3
  for f in terminal failure handoff coverage; do
    if test -f "$d/$f.json"; then sha256sum "$d/$f.json"; fi
  done
done
```
