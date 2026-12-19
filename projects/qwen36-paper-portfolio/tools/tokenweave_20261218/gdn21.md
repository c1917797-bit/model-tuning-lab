# 在 TokenWeave + ALT 上增加 GDN 预填充布局优化

本目录的 `gdn21_deploy.py` 以已验证的 `tw19altlive` 为输入，保留六块工作区预留、提交深度 2 和 62 条内部残差边。输入上限 8064 行时，每秩预留 495452160 字节。新增的计算变化只有 [head-first GDN](../gdn_prefill_20261218/gdn_prefill_probe.py)，将 Q、K 的完整行先按头排列，再做末维归一化。FLA、卷积、逐步解码、状态聚合和写回沿用原生实现，禁用 split。该项是既有工程优化，[历史单独诊断](../mixed_q38_20261218/README.md) 的 GDN 混合步局部耗时减少 10.19%，没有据此推算整模收益。

## 生成与复核

在维护仓库的 `projects/qwen36-paper-portfolio/tools/tokenweave_20261218` 运行。下列 `D`、`R` 与 `admit` 沿用 [Q64_ENTRY.md](Q64_ENTRY.md) 对原机路径的定义。只在已授权、租期充足且通过 MAIN 准入时执行设备步骤。A、B 原始输入和响应留在原机。每个新作业独立准入、释放，运行前复核唯一目录、租期、共享轮转与设备映射。

```bash
set -euo pipefail
set -C
umask 077
python3 -B -m unittest -v test_gdn21
P="$D/tw19altlive"
B="$D/tw21gdn"
S=$(mktemp -d "$D/gdn21-results.XXXXXXXX")
python3 -B gdn21_deploy.py build "$P" "$B" >"$S/built.json"
python3 -B gdn21_deploy.py check "$P" "$B" >"$S/checked.json"
cmp "$S/built.json" "$S/checked.json"
cd "$B"
python3 -B mp_run.py plan "$D/pressure02" verify.json >"$S/q32-plan.json"
```

生成器可独立部署。将 `gdn21_deploy.py` 和 `gdn21_audit.py` 放在同一目录，build 与 check 另传 `--gdn /path/to/gdn_prefill_20261218`。输入为原始 `audit.py`、`gdn_candidate.py` 和 `gdn_prefill_probe.py`，校验源码摘要后再生成。已有部署只能 check。源目录清单 SHA-256 为 `f57065e79ddd85a8240efa0fc5c4750b289fb376bae894c60bae2afa0c489a09`，新目录清单 SHA-256 为 `93f714d8025df211cbd37cd9648098ccc70dae3beb61e0351c1cd8e9b48817fd`。

## 先核对 Q32，再单独计时

```bash
q32_phase() {
    local mode=$1 tag="gdn21-q32-$1-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    local status=0
    python3 -B "$admit" --config "$R/YYP_LEASE_CONFIG.json" --wait-seconds 1200 tp4 "$tag" -- \
        timeout -k 90s 1920s python3 -B "$B/mp_run.py" run "$D/pressure02" "$B/$mode.json"
    local owners=("$R/$tag".*)
    test "${#owners[@]}" = 1
    test -d "${owners[0]}"
    python3 -B audit_mix.py "$D/pressure02" "$mode.json" "${owners[0]}" \
        >"$S/q32-$mode-http.json" || status=$?
    test "$status" = 0 || test "$status" = 2
    python3 -B audit_live.py "${owners[0]}" "$S/q32-$mode-http.json" >"$S/q32-$mode.json"
    printf 'SSE audit rc=%s, review %s/q32-%s.json\n' "$status" "$S" "$mode"
}
q32_phase verify
```

逐层核对四秩 TokenWeave 的 `res2`、`norm2`、`q`，以及全部预填充步每秩 48 次 FLA 适配器输出 BF16 和最终状态 FP32。核对要求有限且逐位一致，包含有符号零。任一缺帧、调用遗漏、旁路、工作进程不匹配、部署摘要不符或数值不一致均阻止计时。核对版的 `gdn21.adapter_pairs` 分 AB 和 BA 两种调用顺序，四秩并行，按秩分别看或求均值。双算、同步、事件和核验开销全部留在核对版。

只有上述同输入检查完整通过才可进入单轮计时诊断。SSE 状态 2 需要审阅 `first_differences` 与 `exact_streams`，另列自由调度失败，禁止据此签发无损或正式配对。计时版每个预填充步记录调度计数、第一处 q 行数和接管数，首个混合步另记形状与 ABI。没有原生重算、事件计时或新增的设备同步。TokenWeave 计时版仍只有首步实际回执，后续资格据引擎日志推断。

```bash
q32_phase measure
python3 -B gdn21_audit.py "$S/q32-verify.json" "$S/q32-measure.json" >"$S/q32-coverage.json"
```

末条命令逐项列出 TokenWeave 可接管行数、GDN 全部及混合步 q 行数相对核对版新增的集合，或分别报告两轮自由调度下 32 条计量请求完全相同的条数。任一区域存在未覆盖行或计量请求不全相同均退出 2。覆盖只针对行数，不能证实不同调度下的所有输入都一致。原生 A 与新 B 的整模指标位于 `q32-measure-http.json`。针对相同条件下的历史 ALT 单轮，需要另列净变化。

## Q64

复用 [Q64_ENTRY.md](Q64_ENTRY.md) 的 `q64_live.py` 流程，从新部署目录中执行，先 verify 再 measure。所有清单及 JSON 存到新证据目录。Q64 核对单独审阅 `workers.gdn21`，再将两份最终 audit JSON 交给同一 `gdn21_audit.py`。测量阶段指定 `--verified` 以重新打开原始证据。先根据 Q32 新增双算开销复核 [采集期限](../../../sparse-prefix-ascend/tools/capacity_q64.py#L110)。1500 秒上限覆盖两次预热和计量，另受作业截止及收尾预留约束。若不足，先报告并调整核对阶段预算。不得缩短请求、降低数值要求或将超时部分样本计入性能。
