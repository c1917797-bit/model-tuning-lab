# Q64 的独立核验时限

[封装](q64_budget21.py) 仅用于新 B 的同输入逐项核验。现有部署、A、计时入口与卡的准入方式保持原样。未确认正向收益前只做离线准备。本地九项测试使用模拟服务、模拟请求和原始采集器。没有连接 yyp，真实传输模块的剩余时间行为仍待原机核查。

## 预算扣在哪一步

[原采集器](../../../sparse-prefix-ascend/tools/capacity_q64.py#L110) 在两次预热之前调用一次 `wire.Deadline(until, 1500)`，后续 32 路并发沿用同一对象。只提高外层 timeout 不能放宽这个上限。[现有入口](q64_live.py) 的阶段时间从模型启动前计算。每阶段仍在真实租约截止前预留 100 秒，原传输层提前 180 秒收口，等待设备的时间在 MAIN 租约内。

| 入口 | 阶段上限 | 就绪后采集上限 |
|---|---:|---:|
| 原始 verify | 2100 s | 1500 s |
| 新 verify | 2850 s | 2250 s |
| 原始 measure | 1710 s | 1500 s |

新阶段截止取启动时 CLOCK_BOOTTIME 加 2850 秒和租约截止减 100 秒中的较小值。沿用原传输层的 Deadline，实际剩余时限可能小于 2250 秒。原机必须保留原始 owner 对启动、等待、清理与时钟的控制，外层 timeout 与释放余量也须落在授权窗口内。

## 来源与复判

- [原始 ALT](ALT.md) 与 [GDN 变体](gdn21.md) 均用原来生成器的 check 先检查部署。封装放在部署目录外。独立传入已绑定的 `LEAN_VARIANT.json` SHA-256。校验每个文件、启动器与审计器组合、`mp_run.py` 和原 CAP。后续变体只有启动器和审核器字节仍与白名单相同时才能直接复用。
- plan 和 audit 加载原始代码。run 在私有 Python 模块中只替换 verify 的阶段截止计算，另将原采集器使用的 Deadline 第二参数从 1500 改为 2250。请求函数、采集器源码、A 与证据锚、输入、预热、并发、输出、模型、设备配置和精度要求均未改变。封装拒绝 measure。
- 原始 `ENTRY_PLAN.json` 的 `launcher_sha` 仍对应部署文件。实际核验运行还必须有 `candidate/Q64_VERIFY_BUDGET.json`。它记录原文件、内存变体与封装的摘要、清单、owner、原始计划摘要、窗口、开始时间、就绪时间、截止和实际剩余秒数。记录只写一次，纳入原机全量 `.evidence` 清单。原始 audit 仍复判原计划、HTTP、四秩、同输入数值和退出，封装额外核对时限回执。单独通过原始 audit 无法证明调整了时限。
- 历史无回执的核验只允许显式 `audit --legacy` 复查，标为实际时限未证实。新回执禁止标成历史。新核验普通 audit 若缺回执则失败。自由调度 34 条有任何分歧仍返回 2，单列差异。不得将核验时间、部分请求、旧 A/B 或有分歧的结果当作无损性能验收。

## 复核命令

按 [Q64_ENTRY.md](Q64_ENTRY.md) 约定设置 `D`、`R`、`admit`、逻辑设备、经核准的 Python 和基础环境。以下 `X` 是放置封装的独立目录，`B` 是已封存生成目录。校验 `X/q64_budget21.py` 与本次源码字节一致。源仓库目录下可先执行 `python3 -B -m unittest -v test_q64_budget21`。

```bash
set -euo pipefail
set -C
umask 077
B="$D/tw21gdn"
M=93f714d8025df211cbd37cd9648098ccc70dae3beb61e0351c1cd8e9b48817fd
# ALT 原部署改用 B="$D/tw19altlive"
# M=f57065e79ddd85a8240efa0fc5c4750b289fb376bae894c60bae2afa0c489a09
S=$(mktemp -d "$D/q64-budget21.XXXXXXXX")
base=(--helpers "$D/pressure02" --frozen "$D/natural-q64.QArrOr70/private/frozen.json" --lists "$S")
v=(--deploy "$B" --manifest-sha256 "$M" --mode verify "${base[@]}")
python3 -B "$X/q64_budget21.py" plan "${v[@]}" >"$S/proposed.json"
```

plan 保留 A 的完整检查，不申请卡。检查 `caller_env_matches_A`、有效租约、证据盘、已核实的收益和本次部署。条件满足才执行下一段，每项作业唯一命名并经共享 MAIN 独立准入。

```bash
TAG="q64-b21-v-$(date -u +%Y%m%dT%H%M%SZ)-$$"
python3 -B "$admit" --config "$R/YYP_LEASE_CONFIG.json" --wait-seconds 1200 tp4 "$TAG" -- \
  timeout -k 90s 2970s python3 -B "$X/q64_budget21.py" run "${v[@]}"
owners=("$R/$TAG".*)
test "${#owners[@]}" = 1
V="${owners[0]}"
(cd "$V" && grep -qx 0 exit_code && sha256sum --quiet -c SHA256SUMS)
(cd "$V" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >"$S/$(basename "$V").evidence")
rc=0
python3 -B "$X/q64_budget21.py" audit "${v[@]}" --owner "$V" >"$S/verified.json" || rc=$?
test "$rc" = 0 || { test "$rc" = 2 && test -s "$S/verified.json"; }
printf 'verify audit exit = %s\n' "$rc"
```

核对回执和差异后，下一阶段使用原 `"$B/q64_live.py"` 的 `--mode measure --verified "$V"`，其他参数为 `"${base[@]}"`。原时限与长程准入仍按原协议。原始审计命令 `python3 -B "$B/q64_live.py" audit --mode verify "${base[@]}" --owner "$V"` 的输出应等于新审计输出移除 `verify_budget` 后的结果。封口后复判只读原清单，不重建或写回原目录。
