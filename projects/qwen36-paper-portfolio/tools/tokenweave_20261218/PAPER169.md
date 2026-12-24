# 正式配对入口的续期检查

[目标](../../../../.agents/INFERENCE_GOAL.md) · [本次回执](../../../../.agents/experiments/exp-20261224-tokenweave-paired-owner-clock.yaml) · [精度续跑](PAPER168.md) · [正式采集入口](run162.py) · [HTTP 客户端](client160.py)

2026-12-24 UTC，yyp 的 Qwen3.8-27B BF16，910B4 物理 2–5 卡，TP4，vLLM 0.30.0+empty、vLLM-Ascend 0.30.0，原生 MTP1、APC、FULL_DECODE_ONLY。此次离线预检不申请设备，不生成候选准入证明。**正式配对仍为两档各 0/3。**

## 为什么需要调整

S160 和 S162 原先用冻结输入目录的上级路径作为服务运行目录及截止时钟的来源。旧窗口已在 09:03:02 UTC 到期，续期 MAIN 在同一台机器的另一目录内建立作业。旧代码会在实际作业与冻结目录不同的情况下拒绝启动、采集或核验。这里是静态路径检查发现的问题，没有失败的正式性能作业。

- [窗口校验](lease169.py)按实际作业父目录查找窗口和 MAIN 配置，核对固定摘要、真实路径、设备映射、原共享调度目录及 owner 程序。启动和客户端采集分别复查 MAIN 身份、系统启动标识、用户、UTC 和启动后时钟，取较早的截止时间。保留原来的启动余量及退出预留。
- 离线复核要求开始、结束时钟已列入 MAIN 文件清单，且完整执行时间在所登记的窗口内。采集入口把窗口和配置摘要写入作业记录，复核时重新生成期望记录并比对。原始权重、输入、服务参数、部署路径与插件仍受原预检约束。
- 续期授权的用途为精度接续。时间和目录检查通过只说明可以定位证据。正式上卡仍须符合用户授权，取得独立候选证明，通过 MAIN 准入。没有放宽数值、自由调度或任务精度要求。

## 已验证范围

[离线校验](validate169.py)确认原窗口已过期，并重读续期第 015 批四个已结束作业的时钟和清单。四份精度记录均未用于性能计时。两档各 34 份冻结输入，重读历史计时共 136 条响应，12 份隔离部署中的 A 组无插件，B 组各带 5 个模块和 2 个入口文件。把部署计划当作独立证明时两档都被拒绝。两档均未启动新服务。本地 136 项、yyp 18 项测试通过。首次回传发生超时，从原机找回两份已完成的预检结果，未重启正在运行的精度进程。

[原计时](PAPER157.md)仍是 32K 单轮 +10.55% 和 64K 单轮 +15.60%，按 10% 计算余量 0.558 秒与 19.087 秒。自由调度 22/32、5/32 请求逐 token 一致。当前 MMLU 以各档连续封存的配对为准，沿用 S168。额外耗时和收益均未重新测量。

## 原机复核

在续期仍有效时于 yyp 仓库根目录执行以下命令。过期后可以核对已保存的脚本和结果摘要，运行时检查会拒绝已过期窗口。重现 S162 本身的旧脚本逐字节检查时，使用原提交 `8981cfc07ce81723c07f2da1069f92a196a228dd` 的文件。原校验目录仍保留。

```bash
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 PYTHONDONTWRITEBYTECODE=1
F="$PWD/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
D="/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr"
N="/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-48h-20261224T090302Z.xcQBvQAK"
S="$D/tw169-window.BWyhrW0T"
Z="$F"
echo "dfba219b1e41f0894fd0e04145119616db2a01b7daf32bec5b3ac9fef6e5f77e  $S/preflight.sha256" | sha256sum --quiet -c -
(cd "$F"; sha256sum --quiet -c "$S/preflight.sha256")
echo "5401c0effdf69bd5fde1ab87ee05d9fe61efbf842f2ebf6e3e36cc6fbdcfb8a3  $S/32.json" | sha256sum --quiet -c -
echo "27709375605485902d38f389265d2c3f47e5b3deedda68e6bf929cea54bd4152  $S/64.json" | sha256sum --quiet -c -
umask 077
OUT=$(mktemp -d "$D/tw169-recheck.XXXXXXXX")
cd "$F"; P="$D/tw160-preflight.SNAKLqFd"
for k in 32 64; do
  /usr/bin/python3.11 -B - "$Z" "$F" "$D" "$N" "$k" "$P" "$OUT/q$k" > "$OUT/$k.json" <<'PY'
import sys,runpy
sys.path[:0]=[sys.argv.pop(1),sys.argv.pop(1)]
runpy.run_module("validate169",run_name="__main__")
PY
done
/usr/bin/python3.11 -B - "$Z" "$F" <<'PY'
import sys,unittest
sys.path[:0]=[sys.argv.pop(1),sys.argv.pop(1)]
unittest.main(module=None,argv=["", "test169","test162","test160"])
PY
cmp "$S/32.json" "$OUT/32.json"
cmp "$S/64.json" "$OUT/64.json"
```
